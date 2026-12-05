"""Frozen A161 P0 ImageNet SR depth runner with a first-image replay interlock."""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import shutil
import signal
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
from unittest.mock import patch

PROJECTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECTS), str(PROJECTS.parent)]

from utils import a161_imagenet as p0
from utils import a161_sr_depth as depth
from utils import a161_sr_evidence as evidence
from utils import diag_a161_paper_table_completion as p0_driver
from utils.a54_session import exclusive

rules, require = p0.protocol, p0.protocol.require
ROOT = Path('/data0/lzy/ZAPS-results/diag_a161_imagenet_sr_depth')
COUNT_KEYS = p0_driver.COSTS


def identity():
    code = p0_driver.code_identity()
    git = p0_driver.git
    require(git('merge-base', evidence.PARENT, code['commit']) == evidence.PARENT and
            not git('diff', '--name-only', '--diff-filter=DMRT', evidence.PARENT, 'HEAD'),
            'Run from the isolated A161 depth checkout with unmodified parent files')
    metrics = ('projects/utils/a161_imagenet.py', 'projects/utils/diag_noise_feasible_zaps.py',
               'projects/utils/metrics.py')
    return dict(**code, p0=evidence.PARENT,
                metric_source={name:rules.digest(PROJECTS.parent/name) for name in metrics})


def preflight(args, root, cfg, gate, state):
    import torch
    from modules.diffusion_model import ImageNetDiffusionModel
    from modules.main_single import load_image_as_tensor

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU preflight requires CUDA_VISIBLE_DEVICES empty')
    require(shutil.disk_usage(root).free >= 3*1024**3, 'Need at least 3 GiB for run artifacts')
    archived, gate['a114_regression'] = p0.archived_regression()
    cfg['replay'] = evidence.replay_baseline()
    cfg['frozen_card'] = p0.file_id(evidence.REPORT/'frozen_card_v2.md', evidence.CARD_SHA)
    gate['parent'] = {}
    evidence.parent_inventory(args.parent_run, gate['parent'])
    gate['parent_cases'] = {}
    cfg['sampler'] = p0.config(depth.TASK)
    cfg['grid'] = archived['grid']
    cfg['operators'] = p0.OPERATORS[depth.TASK]
    cfg['sigma'] = p0.SIGMA
    cfg['model_config'] = ImageNetDiffusionModel.MODEL_CONFIG

    # Probe independent assets so a single missing checkpoint does not hide the rest.
    state['phase'] = 'cpu_assets'
    checks = gate['assets'] = {}
    missing = []

    def check(name, operation):
        try:
            result = operation()
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            checks[name] = dict(status='failed', detail=str(error))
            missing.append(name)
            return None
        checks[name] = dict(status='passed')
        return result

    cfg['checkpoint'] = check('imagenet_checkpoint', lambda: p0.file_id(
        args.checkpoint, archived['checkpoint']['sha256']))
    for image, sha in archived['images'].items():
        check(f'image_{image}', lambda: p0.file_id(args.imagenet_dir/f'{image}.png', sha))
    cfg['model_library'] = check('external_guided_diffusion', lambda: p0.model_library(archived))
    cfg['packages'] = check('runtime_package_versions', evidence.package_identity)
    check('alexnet_backbone', lambda: p0.file_id(
        Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'))

    def alex_calibration():
        from importlib.util import find_spec
        spec = find_spec('lpips')
        require(spec is not None and spec.origin, 'Missing lpips package and Alex v0.1 calibration')
        return p0.file_id(Path(spec.origin).parent/'weights/v0.1/alex.pth')

    check('alex_lpips_calibration', alex_calibration)
    rules.write(root/'gate.json', gate)
    require(not missing, f"CPU real assets failed: {', '.join(missing)}")
    cases = p0.image_cases(args.imagenet_dir, [depth.TASK], archived)
    require(tuple(row['image_id'] for row in cases) == evidence.PANEL and
            all(row['measurement_seed'] == row['seed'] == 1000+int(row['image_id']) for row in cases),
            'P0 ImageNet SR cohort or seed pairing changed')
    cfg['cases'] = cases
    state['phase'] = 'cpu_metric_gate'
    gate['metrics'] = p0.metric_gate(load_image_as_tensor(cases[0]['image']))
    parent_files = gate['parent']['files']
    if 'gate.json' in parent_files:
        parent_gate = rules.read(parent_files['gate.json']['path'])
        require(all(gate['metrics'][key] == parent_gate['metrics'][key] for key in ('convention', 'lpips', 'skimage')) and
                all(gate['metrics'][key]['sha256'] == parent_gate['metrics'][key]['sha256']
                    for key in ('backbone', 'calibration')), 'P0 evaluation fingerprint differs')
    if 'resolved_config.json' in parent_files:
        parent_config = rules.read(parent_files['resolved_config.json']['path'])
        require(parent_config['checkpoint']['sha256'] == cfg['checkpoint']['sha256'] and
                parent_config['model_config'] == cfg['model_config'] and
                {k:v['sha256'] for k, v in parent_config['model_library'].items()} ==
                {k:v['sha256'] for k, v in cfg['model_library'].items()},
                'P0 external model fingerprint differs')

    gate['cpu_observations'] = {}
    for case in cases:
        state.update(phase='cpu_observation', case=case['key'])
        parent = gate['parent_cases'][case['key']] = {}
        evidence.parent_case(args.parent_run, case, parent)
        started = perf_counter()
        truth = load_image_as_tensor(case['image'])
        require(tuple(truth.shape) == (1, 3, p0.SIZE, p0.SIZE) and truth.dtype == torch.float32,
                'P0 image loader shape or precision differs')
        op = p0.operator(case, 'cpu')
        cpu = gate['cpu_observations'][case['key']] = dict(costs={})
        with patch.object(p0, 'operator', return_value=op), evidence.validation_counts(op, cpu['costs']):
            payload, metadata, operator = p0.observation(case, truth)
        require(cpu['costs'] == evidence.EXACT_GATE, 'CPU exact SR validation cost differs')
        path = root/'observations'/f'{case["key"]}.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save(payload, path)
        case['observation'] = dict(**metadata, artifact=p0.file_id(path))
        evidence.parent_case(args.parent_run, case, parent, observation_ready=True)
        cpu.update(operator=operator, seconds=perf_counter()-started)
        rules.write(root/'gate.json', gate)
    cfg['protocol'] = dict(phase='tenth optimization unroll', evaluated_output='formed before optimizer.step',
                           observation='P0 frozen image, exact DPS Resizer, seeded CPU FP32 noise, sigma=0.05',
                           precision='LEGACY_IEEE FP32', gradient_stop=depth.GRAD_RTOL,
                           gradient_floor=depth.GRAD_FLOOR, proxy_envelope=depth.PROXY_RTOL)
    cfg['status'] = 'frozen'


def fingerprint(value):
    import torch

    if isinstance(value, torch.Tensor):
        return p0.tensor_id(value)
    if isinstance(value, dict):
        return {str(k): fingerprint(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [fingerprint(v) for v in value]
    return value


def target_gate(case, truth, payload, report):
    from utils.historical_ffhq_runtime import precision

    start = perf_counter()
    report.update(status='failed', exact_costs={}, repeat={})
    try:
        with precision('LEGACY_IEEE'):
            op = p0.operator(case, 'cuda:0')
            with evidence.validation_counts(op, report['exact_costs']):
                gpu_truth = truth.to('cuda:0')
                report['exact'] = p0.operator_gate(op, gpu_truth)
                report['cpu_relative_l2'] = p0.rel_error(op.H(gpu_truth).cpu(), payload['mean'])
            require(report['cpu_relative_l2'] <= p0.TOL and report['exact_costs'] == evidence.EXACT_GATE,
                    'Target CPU observation parity or exact gate physical cost differs')
            p0.sr_repeat_adjoint_gate(op, (payload['y']-payload['mean']).to('cuda:0'), report['repeat'])
        report['status'] = 'passed'
    finally:
        if 'costs' in report['repeat']:
            cost = report['repeat']['costs']
            # Each repeat attempt is exactly one invocation of the counted parent Hᵀ.
            cost['base_adjoint_actions'] = cost['physical_vjp_attempts']
        report['seconds'] = perf_counter() - start


def save_representative(root, outputs):
    from PIL import Image
    from utils.metrics import _to_uint8_numpy

    destination = root/'representative'
    with TemporaryDirectory(dir=root, prefix='.representative-') as staging:
        images = Path(staging)/'images'
        images.mkdir()
        for arm in depth.ARMS:
            Image.fromarray(_to_uint8_numpy(outputs[arm])).save(images/f'00000_{arm}.png')
        images.rename(destination)
    return {path.name:rules.digest(path) for path in sorted(destination.iterdir())}


def sample_case(case, folder, truth, payload, model, row, state, replay, parent):
    """Spend one prefix, then each suffix once. Gate 00000 before deeper suffixes."""
    import torch
    from utils.diag_shared_prefix_feedback import rng_equal
    from utils.historical_ffhq_runtime import precision

    original = p0.runtime.repaired.exact_diagonal_with_native_straight_through
    y = payload['y'].to(model.device)
    sync = torch.cuda.synchronize if y.is_cuda else lambda: None
    grid = rules.grid()[::-1]
    sampler = p0.config(depth.TASK, size=truth.shape[-1])
    counts, arms = row['counts'], row['arms']
    pairing = row['pairing'] = dict(arm_entry={}, first_gram={}, direction_first={})
    measurements = case['observation']['effective_measurements']
    replay_started = perf_counter() if replay is not None else None
    representative = {} if case['image_id'] == evidence.PANEL[0] else None
    trace_first = first_dir = first_detail = final_rng = k1_output = None

    def save():
        rules.write(folder/'run.json', row)

    def phase(name, operation):
        op = p0.operator(case, model.device, size=truth.shape[-1])
        with precision('LEGACY_IEEE') as applied, depth.sampling_counts(model, op) as counter:
            counts[name] = counter
            row['precision'] = applied
            return p0.clock.clocks(sync, lambda: operation(op, counter))

    def save_replay():
        report = evidence.replay_gate(arms, replay)
        report['evidence_scope'] = parent.get('replay_scope', 'metrics_only')
        report['wall_seconds_through_gate'] = perf_counter() - replay_started
        report['synchronized_prefix_seconds'] = row.get('prefix_seconds')
        report['synchronized_suffix_seconds'] = {
            name: data['timing']['synchronized_suffix_seconds'] for name, data in arms.items()}
        report['offline_scoring_seconds'] = {
            name: data['timing']['offline_metric_seconds'] for name, data in arms.items()}
        row['replay'] = report
        rules.write(folder.parent.parent/'replay.json', report)
        return report

    def first_audit(arm, current, detail):
        nonlocal first_dir, first_detail
        if arm == 'K1':
            first_dir, first_detail = current, detail
            pairing['direction_first'][arm] = dict(status='reference',
                tensors={name:p0.tensor_id(tensor) for name, tensor in current.items()})
        else:
            checks = depth.audit_first(first_dir, current)
            checks['parent_branch_matches'] = first_detail['status'] == detail['status']
            pairing['direction_first'][arm] = checks
            require(checks['status'] == 'passed' and checks['parent_branch_matches'],
                    f'A161 {arm} first input, support or parent step differs')

    with patch.object(p0.runtime.rules, 'configuration', lambda _task: sampler):
        state['phase'] = 'prefix'
        prefix, prefix_seconds = phase('prefix', lambda op, _: p0.runtime.train_prefix(model, op, y, case))
        row['physical']['prefix'] = evidence.validate_phase('prefix', [], counts['prefix'], grid)
        row['prefix_seconds'] = prefix_seconds
        require(prefix['entry']['tau'].tolist() == grid[::-1] and len(prefix['losses']) == 9 and
                all(math.isfinite(loss) for loss in prefix['losses']) and prefix['nfe_counter'] == 270,
                'Frozen A114 prefix grid or history differs')
        entry = fingerprint(prefix['entry'])
        optimizer = fingerprint(prefix['optimizer'])
        row['prefix'] = dict(entry=entry, optimizer=optimizer, losses=prefix['losses'])
        prefix_file = folder/'prefix.pt'
        torch.save(prefix, prefix_file)
        row['artifacts'][prefix_file.name] = rules.digest(prefix_file)
        evidence.parent_diagnostics(parent, 'prefix.pt', prefix)
        save()

        for arm in depth.ARMS:
            state['phase'] = f'suffix_{arm}'
            physical = row['trajectory'][arm] = []
            original_suffix, load_optimizer = p0.runtime._custom_suffix, torch.optim.Adam.load_state_dict

            def checked_optimizer(instance, saved):
                result = load_optimizer(instance, saved)
                actual = fingerprint(instance.state_dict())
                pairing['arm_entry'][arm] = dict(optimizer=actual)
                require(actual == optimizer, f'{arm} restored a different Adam state')
                return result

            def checked_entry(zaps, observed, initial, arm_name):
                actual = fingerprint(p0.clock.snapshot(zaps, initial))
                pairing['arm_entry'][arm]['sampler'] = actual
                require(actual == entry and fingerprint(prefix['entry']) == entry and observed is y,
                        f'{arm} did not start at the shared prefix and RNG')
                return original_suffix(zaps, observed, initial, arm_name)

            def sample(op, counter):
                hook = (patch.object(p0.runtime.repaired, 'exact_diagonal_with_native_straight_through',
                                     depth.direction_hook(original, depth.DEPTH[arm], physical, counter,
                                                          lambda values, detail: first_audit(arm, values, detail)))
                        if arm in depth.DEPTH else nullcontext())
                with hook, patch.object(p0.runtime, '_custom_suffix', checked_entry), \
                     patch.object(torch.optim.Adam, 'load_state_dict', checked_optimizer):
                    return p0.runtime.run_suffix(model, op, y, case, evidence.P0_ARMS[arm], prefix)

            try:
                (output, detail), suffix_seconds = phase(arm, sample)
                state['phase'] = f'validate_{arm}'
                parent_trace = detail['trace']
                accepted_parent = p0.verify_trace(evidence.P0_ARMS[arm], parent_trace, grid, measurements)
                if arm in depth.DEPTH:
                    require(len(physical) == len(grid) and
                            sum(point['parent_status'] == 'CLOSED_DIAGONAL_ACCEPTED' for point in physical) ==
                            accepted_parent and all(0 <= point['accepted'] <= depth.DEPTH[arm] for point in physical),
                            f'{arm} point coverage differs from grid or parent trace')
                    for point, t in zip(physical, grid):
                        point['t'] = t
                row['physical'][arm] = evidence.validate_phase(arm, physical, counts[arm], grid)
                scalar = parent_trace[0]['scalar']
                if arm == 'scalar':
                    trace_first = scalar
                else:
                    gram = p0.sr_first_gram_pair(trace_first, scalar, measurements)
                    pairing['first_gram'][arm] = gram
                    require(gram['status'] == 'passed', f'{arm} first-point Gram differs from scalar')
                if final_rng is None:
                    final_rng = detail['final_rng']
                pairing['arm_entry'][arm]['final_rng'] = fingerprint(detail['final_rng'])
                require(rng_equal(final_rng, detail['final_rng']), f'{arm} suffix RNG differs')
                require(math.isfinite(detail['loss']), f'{arm} terminal observation loss is nonfinite')

                state['phase'] = f'offline_scoring_{arm}'
                start = perf_counter()
                quality = p0.metrics(output, truth)
                metric_seconds = perf_counter()-start
                require(all(math.isfinite(quality[k]) for k in p0.METRICS), f'{arm} nonfinite metrics')
                state['phase'] = f'write_{arm}'
                start = perf_counter()
                trace_file, output_file = folder/f'{arm}_trace.json', folder/f'{arm}.pt'
                rules.write(trace_file, dict(parent=parent_trace, physical=physical))
                torch.save(output, output_file)
                row['artifacts'].update({p.name:rules.digest(p) for p in (trace_file, output_file)})
                arms[arm] = dict(metrics=quality, observation_mse=detail['loss'],
                                 output_tensor=p0.tensor_id(output),
                                 accepted=sum(point['accepted'] for point in physical),
                                 coverage=evidence.coverage(physical), timing=dict(
                                     synchronized_suffix_seconds=suffix_seconds,
                                     method_equivalent_seconds=prefix_seconds+suffix_seconds,
                                     offline_metric_seconds=metric_seconds,
                                     scoring_artifact_seconds=perf_counter()-start))
                if arm == 'K1':
                    k1_output = output
                elif arm in ('K2', 'K4'):
                    arms[arm]['relative_l2_vs_k1'] = p0.rel_error(output, k1_output)
                if arm in ('scalar', 'K1'):
                    state['phase'] = f'parent_artifact_compare_{arm}'
                    parent_arm = evidence.P0_ARMS[arm]
                    evidence.parent_diagnostics(parent, f'{parent_arm}_trace.json', parent_trace, arm)
                    evidence.parent_diagnostics(parent, f'{parent_arm}.pt', output, arm)
                if representative is not None:
                    representative[arm] = output
                save()
                print('A161 SR DEPTH ARM', case['key'], arm, quality, flush=True)
            except BaseException:
                # The count context has already removed its temporary RNG tensor.
                if arm in depth.DEPTH:
                    for point, t in zip(physical, grid):
                        point['t'] = t
                    rules.write(folder/f'{arm}_partial_trace.json', physical)
                if replay is not None and arm in ('scalar', 'K1'):
                    save_replay()
                raise

            if replay is not None and arm == 'K1':
                state['phase'] = 'first_image_parent_replay'
                result = save_replay()
                save()
                require(result['status'] == 'passed', 'First-image scalar/K1 parent replay exceeded the frozen gate')

    pairing['final_rng'] = fingerprint(final_rng)
    if representative is not None:
        try:
            row['representative_pngs'] = save_representative(folder.parent.parent, representative)
        except OSError as error:
            row['representative_png_error'] = str(error)
            print(f'A161 SR DEPTH WARNING representative PNG export: {error}', flush=True)
    row['status'] = 'complete'
    save()


def validate_frozen(cfg, gate, args):
    require(cfg['code'] == identity() and cfg['parent_run'] == str(args.parent_run) and
            cfg['grid'] == rules.grid() and cfg['sampler'] == p0.config(depth.TASK) and
            cfg['budget'] == evidence.budgets() and cfg['replay'] == evidence.replay_baseline(),
            'Frozen CPU protocol changed')
    require(cfg['packages'] == evidence.package_identity(), 'CPU and target package identity differs')
    p0.file_id(cfg['frozen_card']['path'], cfg['frozen_card']['sha256'])
    p0.file_id(cfg['checkpoint']['path'], cfg['checkpoint']['sha256'])
    for asset in cfg['model_library'].values():
        p0.file_id(asset['path'], asset['sha256'])
    for key in ('backbone', 'calibration'):
        asset = gate['metrics'][key]
        p0.file_id(asset['path'], asset['sha256'])
    for parent in (gate['parent'], *gate['parent_cases'].values()):
        for asset in parent['files'].values():
            p0.file_id(asset['path'], asset['sha256'])


def production(args, root, cfg, gate, state):
    import torch
    from modules.diffusion_model import ImageNetDiffusionModel
    from modules.main_single import load_image_as_tensor
    from utils.a67_model_freeze import frozen_network
    from utils.diag_a152_dps_depth_confirmation import gpu_samples, timing_status

    require(args.gpu and os.environ.get('CUDA_VISIBLE_DEVICES') == args.gpu, 'An explicit target card is required')
    state['phase'] = 'verify_frozen_assets'
    validate_frozen(cfg, gate, args)
    require(cfg['model_config'] == ImageNetDiffusionModel.MODEL_CONFIG and
            cfg['model_library'] == p0.model_library(rules.read(p0.EVIDENCE)), 'Model identity differs from preflight')
    state['phase'] = 'target_admission'
    start = perf_counter()
    device = gate['target_admission'] = p0_driver.admitted(args.gpu, 'imagenet')
    gate['target_admission_seconds'] = perf_counter()-start
    rules.write(root/'gate.json', gate)
    cases = cfg['cases']
    require(tuple(case['image_id'] for case in cases) == evidence.PANEL, 'Frozen panel differs')
    state['phase'] = 'load_model'
    start = perf_counter()
    model = ImageNetDiffusionModel(ckpt_path=cfg['checkpoint']['path'], device='cuda:0')
    model.model.eval()
    require({p.dtype for p in model.model.parameters()} == {torch.float32} and
            not model.MODEL_CONFIG['use_fp16'], 'P0 ImageNet model must be FP32')
    torch.cuda.synchronize()
    gate['target_model_load_seconds'] = perf_counter()-start
    gate['target_cases'] = {}
    with frozen_network(model.model):
        for i, case in enumerate(cases):
            start = perf_counter()
            state.update(case=case['key'], phase='case_assets')
            parent = gate['parent_cases'][case['key']]
            payload = p0_driver.checked_observation(case)
            truth = load_image_as_tensor(case['image'])
            state['phase'] = 'target_operator_gate'
            gate_row = gate['target_cases'][case['key']] = {}
            target_gate(case, truth, payload, gate_row)
            rules.write(root/'gate.json', gate)
            folder = root/'cases'/case['key']
            folder.mkdir(parents=True)
            row = dict(case=case, status='running', counts={}, arms={}, trajectory={}, artifacts={}, physical={},
                       device_uuid=device['uuid'], target_gate_seconds=gate_row['seconds'])
            state['rows'].append(row)
            try:
                with gpu_samples(device['uuid']) as samples:
                    sample_case(case, folder, truth, payload, model, row, state,
                                cfg['replay'] if i == 0 else None, parent)
                row.update(gpu_samples=samples, timing_status=timing_status(samples),
                           repeatable_wall_seconds=perf_counter()-start)
                rules.write(folder/'run.json', row)
                rules.write(root/'gate.json', gate)
            except BaseException:
                row.update(status='failed', failed_phase=state['phase'], traceback=traceback.format_exc())
                rules.write(folder/'run.json', row)
                raise
            if i == 0:
                repeatable = row['repeatable_wall_seconds']
                spent = perf_counter()-state['started']+gate['cpu_preflight_seconds']
                estimate = dict(elapsed_through_first_four_arm_image_seconds=spent,
                                first_image_repeatable_wall_seconds=repeatable,
                                projected_total_seconds=spent+9*repeatable,
                                retry_recovery_buffer_seconds=3600)
                gate['wall_time_estimate'] = estimate
                rules.write(root/'gate.json', gate)
                print('A161 SR DEPTH estimated wall time', estimate, flush=True)
            evidence.report(root, state['rows'], complete=False)


def finalize(root, status, gate, state):
    rows = state['rows']
    completed = [row for row in rows if row['status'] == 'complete']
    running = status['mode'] == 'run'
    complete = status['status'] == 'complete'
    totals = evidence.sum_cost([c for r in rows for c in r['counts'].values()], COUNT_KEYS)
    case_gates = list(gate.get('target_cases', {}).values())
    repeat = evidence.sum_cost([g.get('repeat', {}).get('costs', {}) for g in case_gates], evidence.REPEAT_GATE)
    exact = evidence.sum_cost([g.get('exact_costs', {}) for g in case_gates], evidence.EXACT_GATE)
    cpu = evidence.sum_cost([v.get('costs', {}) for v in gate.get('cpu_observations', {}).values()],
                            evidence.EXACT_GATE)
    if complete:
        require([row['case']['image_id'] for row in completed] == list(evidence.PANEL) and
                len(case_gates) == 10 and all(g['status'] == 'passed' for g in case_gates) and
                all(repeat[key] == 10*value for key, value in evidence.REPEAT_GATE.items()) and
                totals['forwards'] == totals['forward_attempts'] == 3900 and
                totals['optimizer_backward_attempts'] == totals['optimizer_backward_completed'] == 130 and
                totals['input_vjp_attempts'] == totals['input_jvp_attempts'] == 0 and
                totals['physical_vjp_attempts'] == totals['physical_vjp_completed'] == totals['base_adjoint_actions'],
                'Frozen full-panel budget or physical VJP ledger differs')
    failures = [dict(case=r['case']['key'], phase=r.get('failed_phase'),
                     counts={part:evidence.sum_cost([count], COUNT_KEYS) for part, count in r['counts'].items()},
                     partial_coverage={arm:evidence.coverage(points) for arm, points in r['trajectory'].items()})
                for r in rows if r['status'] == 'failed']
    # Detailed replay values, tracebacks and per-point ledgers live in the local evidence files.
    replay_path = root/'replay.json'
    replay = rules.read(replay_path) if replay_path.is_file() else {}
    terminal = {key:value for key, value in status.items() if key != 'traceback'}
    summary = dict(**terminal, completed_cases=len(completed), planned_cases=10, sampling_counts=totals,
                   partial_sampling_cases=failures, physical_vjp_uncompleted={
                       stage:ledger['physical_vjp_attempts']-ledger['physical_vjp_completed']
                       for stage, ledger in [('sampling', totals), ('cpu_exact', cpu), ('target_exact', exact),
                                             ('target_repeat', repeat)]},
                   validation_counts=dict(cpu_exact=cpu, target_exact=exact, target_repeat=repeat),
                   budget=evidence.budgets(), wall_estimate=gate.get('wall_time_estimate'),
                   first_image_replay_status=replay.get('status'),
                   first_image_replay_seconds=replay.get('wall_seconds_through_gate'),
                   cpu_preflight_seconds=gate.get('cpu_preflight_seconds'),
                   target_admission_seconds=gate.get('target_admission_seconds'),
                   target_model_load_seconds=gate.get('target_model_load_seconds'),
                   actual_total_wall_seconds=status['phase_seconds']+
                                             ((gate.get('cpu_preflight_seconds') or 0) if running else 0),
                   sampling_clock_scope='Wall time synchronized at each network phase boundary, including phase audits',
                   synchronized_shared_prefix_seconds=sum(r.get('prefix_seconds', 0) for r in rows),
                   target_case_validation_seconds=sum(g.get('seconds', 0) for g in case_gates),
                   synchronized_sampling_seconds=sum(r.get('prefix_seconds', 0) +
                       sum(a['timing']['synchronized_suffix_seconds'] for a in r['arms'].values()) for r in rows),
                   offline_scoring_seconds=sum(a['timing']['offline_metric_seconds']
                                               for r in rows for a in r['arms'].values()))
    if running:
        summary.update(evidence.report(root, rows, complete))
    rules.write(root/'summary.json', summary)
    rules.write(root/'SUMMARY.txt', summary)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'run'))
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--gpu')
    parser.add_argument('--imagenet-dir', type=Path, default=p0.a114.DATA)
    parser.add_argument('--checkpoint', type=Path, default=p0.a114.CHECKPOINT)
    parser.add_argument('--parent-run', type=Path, default=evidence.PARENT_ROOT)
    return parser.parse_args()


def main(args=None):
    args = parse() if args is None else args
    args.parent_run = args.parent_run.resolve()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root/'a161_sr_depth.lock'):
        if args.mode == 'preflight':
            require(set(root.iterdir()) <= {root/'run.log', root/'bootstrap.log', root/'a161_sr_depth.lock'},
                    'Use a new run directory and preserve previous evidence')
            cfg = dict(experiment='A161 ImageNet SR depth', status='qualifying', parent_run=str(args.parent_run),
                       pin=args.pin, arms=list(depth.ARMS), budget=evidence.budgets(),
                       imagenet_dir=str(args.imagenet_dir.resolve()), requested_checkpoint=str(args.checkpoint.resolve()))
            gate = dict(preflight='checking')
        else:
            gate, cfg = (rules.read(root/name) for name in ('gate.json', 'resolved_config.json'))
            require(gate['preflight'] == 'passed' and rules.read(root/'status.json')['status'] == 'preflight_passed',
                    'Preserve this run. A successful fresh CPU preflight is required.')
        state = dict(rows=[], phase='identity', case=None, started=perf_counter())
        status = dict(experiment='A161 ImageNet SR depth', mode=args.mode, status='running',
                      started=p0_driver.time_utc(), pin=args.pin)
        rules.write(root/'status.json', status)
        try:
            code = identity()
            require(code['commit'] == args.pin, 'Execution does not match the supplied immutable pin')
            if args.mode == 'preflight':
                cfg['code'] = code
                preflight(args, root, cfg, gate, state)
                gate['preflight'] = 'passed'
                status['status'] = 'preflight_passed'
            else:
                production(args, root, cfg, gate, state)
                state.update(phase='final_budget', case=None)
                status['status'] = 'complete'
            status.update(finished=p0_driver.time_utc(), phase_seconds=perf_counter()-state['started'])
            if args.mode == 'preflight':
                gate['cpu_preflight_seconds'] = status['phase_seconds']
            finalize(root, status, gate, state)
        except BaseException as error:
            status.update(status='failed', finished=p0_driver.time_utc(), failed_phase=state['phase'],
                          failed_case=state['case'], error=str(error), traceback=traceback.format_exc(),
                          phase_seconds=perf_counter()-state['started'])
            if args.mode == 'preflight':
                gate.update(preflight='failed', cpu_preflight_seconds=status['phase_seconds'])
            finalize(root, status, gate, state)
            raise
        finally:
            if args.mode == 'preflight':
                rules.write(root/'resolved_config.json', cfg)
            rules.write(root/'gate.json', gate)
            rules.write(root/'status.json', status)


def terminate(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    main()
