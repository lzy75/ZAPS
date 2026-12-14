"""A161 P0 adapters for the unchanged A114 shared-prefix comparison."""
from contextlib import ExitStack, contextmanager
import hashlib
from importlib import import_module
import importlib.metadata
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from utils import diag_imagenet_closed_blur as a114
from utils import noise_signal_shrink as shrink
from utils import paper_clock_alignment as protocol
from utils import paper_clock_runtime as clock
from utils import shared_prefix_feedback_runtime as runtime

PROJECTS = Path(__file__).resolve().parents[1]
EVIDENCE = PROJECTS / 'reports/20261204_a161/p0_evidence_v1.json'
TASKS = ('inpainting', 'super_resolution')
ARMS = a114.ARMS
SIZE = 256
SIGMA = .05
TOL = 2e-5
FP32_EPS = 2**-23
SR_PAIR_RTOL = 64 * FP32_EPS
SR_REPEAT_COUNT = 4
SR_REPEAT_RTOL = 64 * FP32_EPS
METRICS = (*a114.METRICS, 'raw_mse')
COMPARE = ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), (ARMS[2], ARMS[0]))
SEED_OFFSETS = {'inpainting': 201000, 'super_resolution': 1000}
OPERATORS = {
    'inpainting': dict(forward='shared RGB pixel mask M*x, full RGB observation',
        native_mapping='M*r', solver_adjoint='M*r', mask_missing_probability=.7,
        mask_rule='torch.rand >= .7, one FP32 1x1x256x256 mask',
        mask_seed_base=2001000, box_size=0, effective_measurements='3 * number of retained pixels'),
    'super_resolution': dict(forward='DPS Resizer(1,3,256,256; scale=.25)',
        native_mapping='exact DPS Resizer transpose', solver_adjoint='exact DPS Resizer transpose',
        interpolation='separable default cubic, antialias enabled, centered coordinates',
        boundary='symmetric index reflection with repeated edge sample',
        effective_measurements=3 * 64 * 64),
}


def file_id(path, expected=None):
    path = Path(path).resolve()
    protocol.require(path.is_file(), f'Missing asset: {path}')
    sha = protocol.digest(path)
    protocol.require(expected is None or sha == expected, f'SHA-256 mismatch: {path} ({sha}, expected {expected})')
    return dict(path=str(path), sha256=sha)


def tensor_id(value):
    array = value.detach().cpu().contiguous().numpy()
    return dict(sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                shape=list(array.shape), dtype=str(array.dtype))


def config(task, size=SIZE, level=3):
    return dict(protocol.config(task), img_size=size, level=level)


def sr_first_gram_pair(first, second, measurements):
    """Audit the original SR scalar calculations at the common suffix entry."""
    discrete = ('noise_energy', 'reason', 'resolved')
    errors = [key for key in discrete if first[key] != second[key]]
    matching_schema = first.keys() == second.keys()
    report = dict(status='failed', same_fields=matching_schema, discrete_mismatches=errors,
                  measurements=measurements, fp32_relative_envelope=SR_PAIR_RTOL, fields={})
    if not matching_schema:
        return report

    # Preserve the zero/positive branches of the original shrinkage calculation.
    # The cross-field tolerances are measured in physical or scalar natural units
    # so cancellation in the inner product or predicted residual is not a divisor.
    clipped_fields = ('weight', 'gamma', 'signal_variance', 'residual_response_dot')
    errors.extend(f'{key}_positive' for key in clipped_fields if key in first and
                  (first[key] > 0) != (second[key] > 0))
    scales = dict(weight=1., gamma=0., signal_variance=SIGMA**2)
    if first['resolved'] and second['resolved']:
        r2 = max(first['residual_energy'], second['residual_energy'])
        d2 = max(first['response_energy'], second['response_energy'])
        scales.update(residual_energy=r2, response_energy=d2,
                      residual_response_dot=math.sqrt(r2)*math.sqrt(d2),
                      predicted_residual=r2, signal_variance=max(r2/measurements, SIGMA**2),
                      gamma=math.sqrt(r2)/math.sqrt(d2))
    for key, scale in scales.items():
        values = (first[key], second[key])
        delta = abs(values[0]-values[1])
        tolerance = SR_PAIR_RTOL * scale
        finite = all(math.isfinite(v) for v in (*values, delta, tolerance))
        report['fields'][key] = dict(
            scalar=values[0] if math.isfinite(values[0]) else None,
            direction=values[1] if math.isfinite(values[1]) else None,
            absolute_difference=delta if finite else None, absolute_tolerance=tolerance if finite else None,
            passed=finite and delta <= tolerance)
    if not errors and all(row['passed'] for row in report['fields'].values()):
        report['status'] = 'passed'
    return report


def verify_trace(arm, trace, grid, measurements):
    if arm == ARMS[0]:
        protocol.require(not trace, 'A114 native suffix has no controller trace')
        return 0
    protocol.require([row['t'] for row in trace] == grid and
                     [row['next_t'] for row in trace] == grid[1:] + [-1],
                     'A114 closure trace grid differs')
    updates = 0
    for index, row in enumerate(trace):
        scalar = row['scalar']
        protocol.require(row['step'] == index and scalar['noise_energy'] == measurements * SIGMA * SIGMA,
                         'A114 shrinkage used a different measurement dimension or noise')
        if scalar['resolved']:
            expected = shrink.select(scalar['residual_response_dot'], scalar['residual_energy'],
                                     scalar['response_energy'], measurements, SIGMA)
            protocol.require(scalar == expected, 'A114 original shrinkage trace differs')
        else:
            protocol.require(scalar['weight'] == scalar['gamma'] == 0. and
                             scalar['reason'] == 'ZERO_RESPONSE_OR_RESIDUAL',
                             'A114 scalar fallback differs')
        if arm == ARMS[1]:
            protocol.require(row['status'] == 'CLOSED_SCALAR', 'A114 scalar suffix used a different solve')
            continue
        initial, final, eta = row['proxy_initial'], row['proxy_final'], row['eta']
        accepted = row['status'] == 'CLOSED_DIAGONAL_ACCEPTED'
        protocol.require(row['autograd_bridge'] == 'closed_forward_native_q_straight_through' and
                         all(math.isfinite(v) for v in (initial, final, eta)) and
                         0 <= final <= initial + 128 * 2**-23 * max(1., initial) and
                         (eta > 0 if accepted else
                          eta == 0 and initial == final and
                          row['status'] in ('ZERO_PROXY_GRADIENT', 'ZERO_PROXY_CURVATURE')),
                         'A114 original diagonal solve, descent or fallback differs')
        updates += int(accepted)
    return updates


def validate_counts(count, forwards, backwards, grid, sr):
    from utils.diag_shared_prefix_feedback import validate
    validate(count, forwards, backwards)
    protocol.require(count['calls'] == grid * (forwards // len(grid)), 'A114 denoiser grid differs')
    if 'physical_vjp_attempts' in count:
        physical = count['base_adjoint_actions'] if sr else 0
        protocol.require(count['physical_vjp_attempts'] == count['physical_vjp_completed'] == physical,
                         'Explicit physical VJP accounting differs')
        if sr:
            protocol.require(count['physical_backend_forwards'] >= count['base_H_actions'] + physical,
                             'DPS Resizer forward accounting differs')


def archived_regression():
    evidence = protocol.read(EVIDENCE)
    manifest = file_id(a114.MANIFEST, evidence['reference_manifest_sha256'])
    protocol.require(evidence['grid'] == protocol.grid() and tuple(evidence['images']) == a114.IMAGES and
                     evidence['checkpoint']['sha256'] == protocol.CHECKPOINTS['imagenet']['sha256'],
                     'Archived ImageNet model, cohort or grid differs')
    complete = evidence['parent_summary']
    cost = complete['recorded_completed_case_cost']
    protocol.require(complete['status']=='complete' and complete['completed_cases']==complete['planned_cases']==20 and
                     cost['forwards']==7200 and cost['optimizer_backward_attempts']==240 and
                     cost['input_vjp_attempts']==cost['input_jvp_attempts']==0, 'A114 archive completion differs')
    extensions = {'projects/utils/equal_nfe_feedback_runtime.py', 'projects/utils/shared_prefix_feedback_runtime.py'}
    for name, sha in evidence['matched_sources'].items():
        if name in extensions:
            import subprocess
            original = subprocess.check_output(['git', 'show', f'e87e714d248b6ecb9594c745416c5fe967f31570:{name}'],
                                               cwd=PROJECTS.parent)
            protocol.require(hashlib.sha256(original).hexdigest() == sha, f'P0 ancestor source differs: {name}')
        else:
            file_id(PROJECTS.parent / name, sha)
    grid = evidence['grid'][::-1]
    for task, probe in evidence['replay_probes'].items():
        protocol.require(config(task) == a114.config(task), f'A114 configuration differs for {task}')
        validate_counts(probe['prefix'], 270, 9, grid, False)
        for arm, row in probe['arms'].items():
            validate_counts(row['counts'], 30, 1, grid, False)
            protocol.require(all(math.isfinite(v) for v in row['metrics'].values()),
                             f'Nonfinite A114 archived metric: {task}/{arm}')
            first = row['first_step']
            if first:
                verify_trace(arm, [dict(first, step=0, next_t=-1)], [grid[0]], 3*SIZE*SIZE)
        protocol.require(probe['arms'][ARMS[1]]['first_step']['scalar'] ==
                         probe['arms'][ARMS[2]]['first_step']['scalar'],
                         f'A114 frozen initial Gram differs for {task}')
    return evidence, dict(status='passed', reference_manifest=manifest, source=file_id(EVIDENCE),
        scope='Archived 00000 runs, counts, initial controller Gram and pinned P0 ancestor byte parity',
        extended_sources={name: file_id(PROJECTS.parent / name) for name in sorted(extensions)},
        archived_commit=evidence['parent_archive'], execution_commit=evidence['parent_code'],
        forwards=0, optimizer_backwards=0)


def image_cases(image_dir, tasks, evidence):
    from PIL import Image
    cases = []
    for image_id, sha in evidence['images'].items():
        image = file_id(image_dir / f'{image_id}.png', sha)
        with Image.open(image['path']) as png:
            protocol.require(png.format == 'PNG' and png.size == (SIZE, SIZE), f'Invalid PNG: {image}')
            png.verify()
        number = int(image_id)
        for task in tasks:
            cases.append(dict(dataset='imagenet', task=task, image_id=image_id, image=image['path'],
                              image_sha256=sha, seed=1000+number, sigma=SIGMA,
                              measurement_seed=SEED_OFFSETS[task]+number,
                              mask_seed=2001000+number if task == 'inpainting' else None,
                              key=f'imagenet_{task}_{image_id}_s{1000+number}'))
    return cases


def operator(case, device, mask=None, size=SIZE, kernel=None):
    import torch
    from modules.degradations import get_operator
    task = case['task']
    if task == 'super_resolution':
        return get_operator(task, device=device, scale_factor=4, noise_sigma=0., in_shape=(1, 3, size, size))
    if task == 'inpainting':
        op = get_operator(task, device=device, random_ratio=.7, mode='random', box_size=0,
                          noise_sigma=0., seed=-1)
        if mask is None:
            gen = torch.Generator(device='cpu').manual_seed(case['mask_seed'])
            mask = (torch.rand((1, 1, size, size), generator=gen, device='cpu', dtype=torch.float32) >= .7).float()
        protocol.require(tuple(mask.shape) == (1, 1, size, size) and mask.dtype == torch.float32 and
                         bool(((mask == 0) | (mask == 1)).all()), 'Invalid RGB-shared frozen mask')
        op._mask_cache = mask.to(device)
        return op
    return runtime.make_operator(case, device, size=size, kernel=kernel)


def rel_error(first, second):
    return float((first.double()-second.double()).norm()/second.double().norm().clamp_min(1e-30))


def operator_gate(op, truth):
    import torch
    check = torch.Generator(device='cpu').manual_seed(161)
    probe = torch.randn(truth.shape, generator=check).to(truth.device)
    signal = op.H(probe)
    reference = torch.randn(signal.shape, generator=check).to(truth.device)
    adjoint = op.transpose(reference)
    with torch.enable_grad():
        inp = probe.detach().requires_grad_()
        vjp, = torch.autograd.grad(op.H(inp), inp, reference)
        resid = reference.detach().requires_grad_()
        reverse, = torch.autograd.grad(op.transpose(resid), resid, probe)
    left = float((signal.double()*reference.double()).sum())
    right = float((probe.double()*adjoint.double()).sum())
    # Scale by norms instead of a potentially near-zero random-sign inner product.
    bilinear = abs(left-right) / max(float(signal.double().norm()*reference.double().norm()), 1e-30)
    errors = dict(vjp=rel_error(adjoint, vjp), transpose_backward=rel_error(reverse, signal),
                  bilinear=bilinear, linear_zero=float(op.H(torch.zeros_like(probe)).abs().max()))
    protocol.require(all(math.isfinite(v) and v <= TOL for v in errors.values()), f'Exact adjoint gate failed: {errors}')
    return dict(status='passed', errors=errors, tolerance=TOL, shape=list(signal.shape),
                explicit_physical_vjp=4 if hasattr(op, 'down_sample') else 2, forwards=0)


def sr_repeat_adjoint_gate(op, residual, report):
    """Repeat the actual target Hᵀ on one identical FP32 measurement per SR case."""
    import torch

    report.update(status='failed', input=tensor_id(residual), repeats=SR_REPEAT_COUNT,
                  relative_tolerance=SR_REPEAT_RTOL, output_sha256=[], pairs=[],
                  costs=dict(denoiser_forwards=0, optimizer_backwards=0,
                             score_input_vjp=0, score_input_jvp=0, physical_backend_forwards=0,
                             physical_vjp_attempts=0, physical_vjp_completed=0))
    cost = report['costs']

    def count_backend(*_):
        cost['physical_backend_forwards'] += 1

    outputs = []
    start = perf_counter()
    hook = op.down_sample.register_forward_pre_hook(count_backend)
    try:
        with torch.no_grad():
            for _ in range(SR_REPEAT_COUNT):
                cost['physical_vjp_attempts'] += 1
                result = op.transpose(residual).detach().cpu()
                cost['physical_vjp_completed'] += 1
                protocol.require(result.dtype == torch.float32 and torch.isfinite(result).all(),
                                 'Nonfinite or non-FP32 repeated SR adjoint')
                report['output_sha256'].append(tensor_id(result)['sha256'])
                outputs.append(result.double())
        for j, second in enumerate(outputs):
            for i, first in enumerate(outputs[:j]):
                diff = (first-second).abs()
                relative = float(diff.norm() / max(first.norm(), second.norm(), 1e-30))
                report['pairs'].append(dict(first=i+1, second=j+1, relative_l2=relative,
                                            maximum_absolute=float(diff.max())))
        report['maximum_relative_l2'] = max(pair['relative_l2'] for pair in report['pairs'])
        protocol.require(report['maximum_relative_l2'] <= SR_REPEAT_RTOL,
                         f"Repeated SR adjoint drift: {report['maximum_relative_l2']} > {SR_REPEAT_RTOL}")
        protocol.require(cost['physical_vjp_attempts'] == cost['physical_vjp_completed'] ==
                         cost['physical_backend_forwards'] == SR_REPEAT_COUNT,
                         'Repeated SR adjoint cost differs')
        report['status'] = 'passed'
    finally:
        hook.remove()
        report['seconds'] = perf_counter()-start


def observation(case, truth, *, op=None):
    import torch
    if op is None:
        op = operator(case, 'cpu', size=truth.shape[-1])
    with torch.no_grad():
        mean = op.H(truth)
        gen = torch.Generator(device='cpu').manual_seed(case['measurement_seed'])
        noise = torch.randn(mean.shape, dtype=torch.float32, device='cpu', generator=gen)
        y = mean + SIGMA * noise
    mask = getattr(op, '_mask_cache', None)
    realized = y.double() - mean.double()
    if mask is not None:
        active = mask.bool().expand_as(y)
        fraction = float(active.float().mean())
        protocol.require(.28 <= fraction <= .32, f'Mask rate outside declared range: {fraction}')
        protocol.require(torch.count_nonzero(mean[~active]) == 0, 'Clean masked coordinates must be zero')
        effective = int(active.sum())
        realized = realized[active]
    else:
        effective = y.numel()
    rms = float(realized.square().mean().sqrt())
    protocol.require(abs(rms/SIGMA-1) <= .04 and torch.isfinite(y).all(),
                     f'Observation noise or finite-value gate failed: rms={rms}')
    protocol.require((y.double()-mean.double()-SIGMA*noise.double()).abs().max() <= 5e-7,
                     'Additive observation roundoff exceeded FP32 bound')
    tensors = dict(y=y, mean=mean, mask=mask, standard_noise=noise)
    metadata = dict(effective_measurements=effective, observed_noise_rms=rms,
                    **{name:tensor_id(value) if value is not None else None for name,value in tensors.items()})
    return tensors, metadata, operator_gate(op, truth)


def metrics(output, truth):
    import torch
    from utils.diag_noise_feasible_zaps import metrics as historical_metrics
    protocol.require(output.shape == truth.shape and torch.isfinite(output).all(), 'Invalid terminal image')
    return dict(**historical_metrics(output, truth), raw_mse=float((output.double()-truth.double()).square().mean()))


def model_library(evidence):
    archive = evidence['guided_diffusion_reference']
    file_id(PROJECTS.parent/archive['path'], archive['sha256'])
    actual = {}
    for module, digest in archive['modules'].items():
        try:
            path = import_module(module).__file__
        except ImportError as error:
            raise ValueError(f'Missing frozen model library {module}; add the server A114 guided_diffusion parent to PYTHONPATH') from error
        actual[module] = file_id(path, digest)
    return actual


def metric_gate(truth):
    import torch
    import lpips
    from torchvision.models import AlexNet_Weights
    weights = AlexNet_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
    backbone = file_id(Path(torch.hub.get_dir()) / 'checkpoints' / weights)
    protocol.require(backbone['sha256'].startswith('7be5be79'), 'Alex LPIPS backbone SHA prefix differs')
    calibration = file_id(Path(lpips.__file__).parent / 'weights/v0.1/alex.pth')
    start = perf_counter()
    row = metrics((truth*.87+.03).clamp(-1., 1.), truth)
    protocol.require(row['raw_mse'] > 0 and 0 < row['psnr'] < 100 and -1 <= row['ssim'] <= 1 and
                     row['lpips'] >= 0, f'Historical metric smoke gate failed: {row}')
    return dict(status='passed', values=row, seconds=perf_counter()-start,
                convention='uint8 PSNR, uint8 RGB SSIM win=11, CPU LPIPS Alex v0.1, unclamped raw model-domain MSE',
                lpips=importlib.metadata.version('lpips'), skimage=importlib.metadata.version('scikit-image'),
                backbone=backbone, calibration=calibration)


@contextmanager
def phase_counters(model, op, *, response_ad=False):
    """Separate explicit physical pullbacks from score-input derivative calls."""
    import torch
    import torch._dynamo  # Initialize Adam dependencies before instrumenting autograd.
    from modules.wavelet import OrthogonalDWT2D

    with clock.counters(model.model) as count, ExitStack() as stack:
        count.update(physical_vjp_attempts=0, physical_vjp_completed=0, physical_backend_forwards=0,
                     resizer_backward_replays=0, input_jvp_attempts=0, dwt_analysis=0, dwt_synthesis=0)
        base = getattr(op, 'base', op)
        count['native_mapping_actions'] = 0
        physical = False
        grad_depth = 0
        forwarding = False
        forward, transpose, grad = op.H, base.transpose, torch.autograd.grad

        def apply_forward(value):
            nonlocal forwarding
            if physical:
                return forward(value)
            count['base_H_actions'] += 1
            forwarding = True
            try:
                return forward(value)
            finally:
                forwarding = False

        def apply_transpose(value):
            nonlocal physical
            count['base_adjoint_actions'] += 1
            physical = True
            try:
                return transpose(value)
            finally:
                physical = False

        def autograd_grad(*args, **kwargs):
            nonlocal grad_depth
            if not physical and response_ad:
                kind = 'checkpoint_nested_grad' if grad_depth else 'audited_response_grad'
                key = kind + '_attempts'
                count[key] = count.get(key, 0) + 1
                grad_depth += 1
                try:
                    result = grad(*args, **kwargs)
                finally:
                    grad_depth -= 1
                key = kind + '_completed'
                count[key] = count.get(key, 0) + 1
                return result
            if not physical:
                count['input_vjp_attempts'] += 1
                raise RuntimeError('A114 suffix performed an unexpected explicit score-input VJP')
            count['physical_vjp_attempts'] += 1
            result = grad(*args, **kwargs)
            count['physical_vjp_completed'] += 1
            return result

        def counted(method, key):
            def call(*args, **kwargs):
                count[key] += 1
                return method(*args, **kwargs)
            return call

        def reject_jvp(*args, **kwargs):
            count['input_jvp_attempts'] += 1
            raise RuntimeError('A114 suffix performed an unexpected input JVP')

        stack.enter_context(patch.object(op, 'H', apply_forward))
        stack.enter_context(patch.object(base, 'transpose', apply_transpose))
        if base is not op:
            stack.enter_context(patch.object(op, 'transpose', counted(op.transpose, 'native_mapping_actions')))
        stack.enter_context(patch.object(torch.autograd, 'grad', autograd_grad))
        stack.enter_context(patch.object(torch.autograd.functional, 'jvp', reject_jvp))
        if response_ad:
            jvp = torch.func.jvp

            def audit_jvp(*args, **kwargs):
                key = 'audited_response_jvp_attempts'
                count[key] = count.get(key, 0) + 1
                result = jvp(*args, **kwargs)
                key = 'audited_response_jvp_completed'
                count[key] = count.get(key, 0) + 1
                return result

            stack.enter_context(patch.object(torch.func, 'jvp', audit_jvp))
        else:
            stack.enter_context(patch.object(torch.func, 'jvp', reject_jvp))
        for name in ('analysis', 'synthesis'):
            stack.enter_context(patch.object(OrthogonalDWT2D, name,
                                counted(getattr(OrthogonalDWT2D, name), 'dwt_'+name)))
        if hasattr(base, 'down_sample'):
            def backend_call(*_):
                count['physical_backend_forwards'] += 1
                if not physical and not forwarding:
                    count['resizer_backward_replays'] += 1
            stack.callback(base.down_sample.register_forward_pre_hook(backend_call).remove)
        yield count


def sample_case(case, folder, truth, payload, model, observation_meta, *, kernel=None, experiment=None):
    import torch
    from utils.diag_shared_prefix_feedback import rng_equal
    from utils.historical_ffhq_runtime import precision

    y = payload['y'].to(model.device)
    sync = torch.cuda.synchronize if y.is_cuda else lambda: None
    mask = payload['mask']
    grid = experiment.grid if experiment else protocol.grid()[::-1]
    counts, arms = {}, {}
    proto = experiment.sampler if experiment else config(case['task'], size=truth.shape[-1])
    sr = case['task'] == 'super_resolution'
    art = {}
    record = folder / 'run.json'
    journal = dict(case=case, status='running', observation=observation_meta, counts=counts,
                   arms=arms, artifacts=art)
    build = experiment.operator if experiment else operator
    order = experiment.arms if experiment else ARMS
    steps = len(grid)
    protocol.write(record, journal)

    def run_phase(name, operation, forwards, backwards, *, custom_response=False):
        journal['phase'] = name
        op = build(case, model.device, mask, size=truth.shape[-1], kernel=kernel)
        try:
            with precision('LEGACY_IEEE') as prec, phase_counters(model, op, response_ad=custom_response) as count:
                counts[name] = count
                journal['precision'] = prec
                result, seconds = clock.clocks(sync, lambda: operation(op))
        finally:
            protocol.write(record, journal)
        if not custom_response:
            validate_counts(count, forwards, backwards, grid, sr)
        return result, seconds

    # Both stages use A102's native prefix and original suffix entry points.
    prefix_check = experiment.check_prefix if experiment else None
    prefix, prefix_seconds = run_phase('prefix', lambda op: runtime.train_prefix(
        model, op, y, case, config=proto, check=prefix_check), 9 * steps, 9)
    entry = prefix['entry']
    protocol.require(entry['tau'].tolist() == grid[::-1] and
                     all(math.isfinite(loss) for loss in prefix['losses']) and
                     len(prefix['losses']) == 9 and prefix['nfe_counter'] == 9 * steps,
                     'Invalid A114 prefix')
    prefix_file = folder / 'prefix.pt'
    torch.save(prefix, prefix_file)
    art[prefix_file.name] = protocol.digest(prefix_file)
    journal['pairing'] = dict(entry_cpu_rng=tensor_id(entry['cpu_rng']),
        entry_cuda_rng=[tensor_id(state) for state in entry['cuda_rng']],
        initial_noise=tensor_id(entry['initial']), prefix_artifact=art[prefix_file.name],
        arm_order=list(order))
    journal.update(prefix_seconds=prefix_seconds, prefix_losses=prefix['losses'])
    if experiment:
        journal['pairing']['parent_prefix_diagnostic'] = experiment.prefix_ready(prefix, counts['prefix'])
    final_rng, first_grams = None, {}
    for arm in order:
        native_arm = experiment.native_arm(arm) if experiment else arm
        check_entry = experiment.check_suffix(prefix, y) if experiment else None
        diagonal = experiment.diagonal(arm) if experiment else None
        response_update = getattr(experiment, 'response_update', None)
        opts = {'response_update': response_update(arm)} if response_update else {}
        response_plan = getattr(experiment, 'response_plan', None)
        bespoke = response_plan(arm) if response_plan else None
        if bespoke is None:
            suffix_f, suffix_b = steps, 1
            (output, detail), seconds = run_phase(
                arm, lambda op: runtime.run_suffix(model, op, y, case, native_arm, prefix,
                                                   config=proto, check=check_entry, diagonal=diagonal, **opts),
                suffix_f, suffix_b)
        else:
            run_response, suffix_f, suffix_b = bespoke
            (output, detail), seconds = run_phase(
                arm, lambda op: run_response(model, op, y, prefix, proto, check_entry, counts[arm]),
                suffix_f, suffix_b, custom_response=True)
        updates = (experiment.verify_suffix(arm, detail['trace'], counts[arm], observation_meta)
                   if experiment else verify_trace(arm, detail['trace'], grid, observation_meta['effective_measurements']))
        if detail['trace']:
            scalar = detail['trace'][0]['scalar']
            family = detail.get('gram_family', 'scalar')
            first_gram = first_grams.get(family)
            if first_gram is None:
                first_grams[family] = scalar
                if family == 'scalar':
                    journal['pairing']['first_gram_reference'] = arm
                else:
                    journal['pairing'].setdefault('first_gram_reference_by_family', {})[family] = arm
            elif sr:
                pair = sr_first_gram_pair(first_gram, scalar, observation_meta['effective_measurements'])
                journal['pairing']['sr_first_gram'] = pair
                journal['pairing'].setdefault('sr_first_gram_by_arm', {})[arm] = pair
                protocol.write(record, journal)
                protocol.require(pair['status'] == 'passed', 'Initial SR scalar and direction Gram differ')
            else:
                protocol.require(scalar == first_gram, 'Initial scalar and direction Gram differ')
        if final_rng is None:
            final_rng = detail['final_rng']
        same_rng = rng_equal(final_rng, detail['final_rng'])
        journal['pairing'].setdefault('suffix_rng_by_arm', {})[arm] = dict(
            matched=same_rng, cpu=tensor_id(detail['final_rng']['cpu']),
            cuda=[tensor_id(state) for state in detail['final_rng']['cuda']])
        if not same_rng:
            protocol.write(record, journal)
            raise ValueError('A114 suffix RNG differs across arms')
        protocol.require(math.isfinite(detail['loss']), 'Nonfinite terminal observation loss')
        start = perf_counter()
        quality = metrics(output, truth)
        if experiment:
            quality['physical_rmse'] = detail['physical_rmse']
        metric_seconds = perf_counter()-start
        trace_path = folder / f'{arm}_trace.json'
        output_path = folder / f'{arm}.pt'
        protocol.write(trace_path, detail['trace'])
        torch.save(output, output_path)
        art.update({p.name:protocol.digest(p) for p in (trace_path, output_path)})
        arms[arm] = dict(metrics=quality, metric_seconds=metric_seconds, suffix_seconds=seconds,
            method_equivalent_seconds=prefix_seconds+seconds, method_equivalent_forwards=9 * steps + suffix_f,
            method_equivalent_optimizer_backwards=9 + suffix_b, observation_mse=detail['loss'],
            accepted_direction_steps=updates, original_module_counts=detail['module_counts'])
        if experiment:
            experiment.retain(arm, output, detail['trace'])
        protocol.write(record, journal)
        print('A161 P0 ARM', case['key'], arm, quality, flush=True)
    journal['pairing'].update(final_cpu_rng=tensor_id(final_rng['cpu']),
        final_cuda_rng=[tensor_id(state) for state in final_rng['cuda']])
    journal.update(status='complete', phase='complete')
    protocol.write(record, journal)
    return journal
