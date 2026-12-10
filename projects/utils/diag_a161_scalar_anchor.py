"""A161 three-arm db4 K1 validation. Run preflight with CUDA hidden first."""
from collections import Counter
from contextlib import ExitStack, contextmanager
import csv
from importlib import metadata
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median
import sys
from unittest.mock import patch

PROJECTS = Path(__file__).resolve().parents[1]
REPO = PROJECTS.parent
sys.path[:0] = [str(PROJECTS), str(REPO)]

from utils import a161_anchor_runtime as runtime
from utils import a161_imagenet as p0
from utils import paper_clock_alignment as protocol
from utils.a161_anchor import Anchor
from utils.historical_ffhq_runtime import precision

MANIFEST = PROJECTS / 'reports/20261209_a161_anchor/paired_inputs_v1.json'
CARD = PROJECTS / 'experiment_cards/A161_scalar_anchored_k1_v2.md'
PRESETS = {'sr': (('imagenet', 'super_resolution'), ('ffhq', 'super_resolution')),
           'boundary_blur': (('ffhq', 'inpainting'), ('ffhq', 'motion_deblur'))}
SIGMA = .05
ARMS = ('scalar', 'K1', 'anchored_K1')
METRICS = ('psnr', 'ssim', 'lpips', 'raw_mse', 'physical_rmse')
REPLAY_LIMITS = dict(psnr=.002, ssim=.0002, lpips=.0002, raw_mse=2e-6)
require = protocol.require


def save(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


file_id, tensor_id = p0.file_id, p0.tensor_id


def configured_cells(args, manifest, presets=PRESETS):
    from PIL import Image

    cells = []
    for dataset, task in presets[args.preset]:
        if dataset == 'imagenet':
            source = manifest[dataset]
            sampler = dict(protocol.config(task), img_size=256)
            cases = [dict(image_id=i, image_sha256=sha, seed=1000+int(i), measurement_seed=1000+int(i),
                          key=f'imagenet_{task}_{i}_s{1000+int(i)}', mask_seed=None, sigma=SIGMA)
                     for i, sha in source['images'].items()]
        else:
            source = manifest[dataset]['cells'][task]
            sampler, cases = source['sampler'], source['cases']
        directory = Path(args.imagenet_dir if dataset == 'imagenet' else args.ffhq_dir)
        cohort = tuple(f'{i:05d}' for i in (range(10) if dataset == 'imagenet' else range(20, 30)))
        require(tuple(c['image_id'] for c in cases) == cohort and source['grid'] == protocol.grid()[::-1] and
                all(case['sigma'] == SIGMA for case in cases) and len({c['image_sha256'] for c in cases}) == 10,
                f'Unexpected {dataset}/{task} panel or grid')
        pairs = []
        for case in cases:
            identity = file_id(directory / (case['image_id'] + '.png'), case['image_sha256'])
            with Image.open(identity['path']) as png:
                require(png.format == 'PNG' and png.size == (256, 256), f'Not a 256x256 PNG: {identity}')
                png.verify()
            pairs.append(dict(case, image=identity['path'], dataset=dataset, task=task, grid=source['grid']))
        kernel = source.get('kernel')
        if kernel:
            kernel = file_id(args.motion_kernel or kernel['path'], kernel['sha256'])
        cells.append(dict(name=f'{dataset}_{task}', dataset=dataset, task=task, cases=pairs, sampler=sampler,
                          kernel=kernel, sources={k: v for k, v in source.items() if k.endswith('source')},
                          replay=source.get('replay'), scalar_replay=source.get('scalar_replay')))
    return cells


def load_kernel(desc):
    import numpy as np

    if desc is None:
        return None
    kernel = np.load(file_id(desc['path'], desc['sha256'])['path'], allow_pickle=False)
    require(kernel.shape == (61, 61) and kernel.dtype == np.float32 and np.isfinite(kernel).all() and
            (kernel >= 0).all() and kernel.sum() > 0, 'Invalid frozen motion kernel')
    return kernel


@contextmanager
def operator_ledger(op, count):
    """Separate physical validation and observation work from method budgets."""
    import torch

    count.update(H=0, Ht=0, backend_H=0, physical_vjp=0, physical_vjp_completed=0)
    base = getattr(op, 'base', op)

    def counted(fn, key):
        def call(*args, **kwargs):
            count[key] += 1
            return fn(*args, **kwargs)
        return call

    def backend(*_):
        count['backend_H'] += 1

    grad = torch.autograd.grad

    def physical_grad(*args, **kwargs):
        count['physical_vjp'] += 1
        result = grad(*args, **kwargs)
        count['physical_vjp_completed'] += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(op, 'H', counted(op.H, 'H')))
        stack.enter_context(patch.object(base, 'transpose', counted(base.transpose, 'Ht')))
        stack.enter_context(patch.object(torch.autograd, 'grad', physical_grad))
        if hasattr(base, 'down_sample'):
            stack.callback(base.down_sample.register_forward_pre_hook(backend).remove)
        yield


def observation(case, truth, kernel, device, count):
    """FFHQ retains the historical target-device mask and noise rule."""
    import torch

    archived = case.get('archived_observation')
    payload = None
    if archived and Path(archived['path']).is_file():
        file_id(archived['path'], archived['sha256'])
        payload = torch.load(archived['path'], map_location='cpu', weights_only=True)
        require(isinstance(payload, dict) and {'y', 'mask'} <= payload.keys() and
                isinstance(payload['y'], torch.Tensor), 'Unexpected archived observation payload')
    mask = payload['mask'] if payload else None
    op = runtime.make_operator(case, device, mask=mask, kernel=kernel)
    with torch.no_grad(), operator_ledger(op, count):
        mu = op.H(truth.to(device))
        mask = getattr(op, '_mask_cache', None)
        if payload:
            require((mask is None) == (payload['mask'] is None), 'Archived mask presence differs')
            y = payload['y'].to(device)
            noise = (y - mu) / SIGMA
        else:
            gen = torch.Generator(device=device).manual_seed(case['measurement_seed'])
            noise = torch.randn(mu.shape, dtype=torch.float32, device=device, generator=gen)
            y = mu + SIGMA * noise
    require(y.shape == mu.shape and y.dtype == torch.float32 and torch.isfinite(y).all(), 'Invalid observation tensor')
    residual = y.double() - mu.double()
    if mask is not None:
        keep = mask.bool().expand_as(y)
        require(.28 <= float(keep.float().mean()) <= .32, 'Inpainting retained fraction differs')
        residual = residual[keep]
    rms = float(residual.square().mean().sqrt())
    require(abs(rms / SIGMA - 1.) <= .04, f'Observation noise RMS differs: {rms}')
    tensors = {name: val.detach().cpu() if val is not None else None for name, val in
               dict(y=y, mask=mask, mean=mu, standard_noise=noise).items()}
    provenance = dict(**{name: tensor_id(val) if val is not None else None for name, val in tensors.items()},
                      observed_noise_rms=rms,
                      effective_measurements=residual.numel(), archive=archived if payload else None,
                      origin='archive' if payload else f'{device} seeded FP32 regeneration')
    return tensors, provenance


def store_observation(root, case, payload, meta):
    import torch

    path = root/'observations'/f'{case["key"]}.pt'
    path.parent.mkdir(exist_ok=True)
    torch.save(payload, path)
    case['observation'] = dict(meta, artifact=file_id(path))


def freeze_imagenet_observation(root, case, payload, obs, parent_root):
    import torch

    parent = imagenet_artifacts(parent_root, case)
    verify_parent_observation(obs, parent)
    if 'observation' in parent:
        archive = parent['observation']
        saved = torch.load(file_id(archive['path'], archive['sha256'])['path'], map_location='cpu', weights_only=True)
        require(isinstance(saved, dict) and saved.keys() == payload.keys(),
                'A161 P0 archived ImageNet observation keys differ from frozen protocol')
        for name, value in saved.items():
            fingerprint = tensor_id(value) if value is not None else None
            require(fingerprint == obs[name], f'A161 P0 archived ImageNet observation {name} differs from frozen protocol')
        payload = saved
    obs.update(origin='archive' if 'observation' in parent else 'CPU seeded FP32 regeneration',
               archive=parent.get('observation'), parent_fingerprints=parent.get('observation_fingerprints'),
               parent_fingerprint_source=parent.get('fingerprint_source'))
    store_observation(root, case, payload, obs)


def prepare(args, root, gates, execution, identity):
    from dataclasses import asdict

    anchor = Anchor(float(os.getenv('A161_ANCHOR_DAMPING', '.1')), float(os.getenv('A161_ANCHOR_RADIUS', '.5')))
    prepare_paired(args, root, gates, execution, identity, PRESETS, CARD, dict(anchor=asdict(anchor)))


def prepare_paired(args, root, gates, execution, identity, presets, card, controls, *,
                   configure=None, imagenet_observer=None, extra_packages=()):
    import torch
    from modules.diffusion_model import ImageNetDiffusionModel, FFHQDiffusionModel
    from modules.main_single import load_image_as_tensor

    execution['operation'] = 'cpu_preflight'
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available(),
            'CPU preflight requires CUDA_VISIBLE_DEVICES empty')
    manifest = protocol.read(MANIFEST)
    cells = (configure or configured_cells)(args, manifest, presets)
    datasets = dict.fromkeys(cell['dataset'] for cell in cells)
    checkpoints = {key: file_id(getattr(args, key + '_checkpoint') or manifest[key]['checkpoint']['path'],
                                manifest[key]['checkpoint']['sha256']) for key in datasets}
    evidence, gates['a114_regression'] = p0.archived_regression()
    config = dict(code=identity, preset=args.preset, **controls, sigma=SIGMA, manifest=file_id(MANIFEST),
                  card=file_id(card), cells=cells, checkpoints=checkpoints, model_library=p0.model_library(evidence),
                  models=dict(imagenet=ImageNetDiffusionModel.MODEL_CONFIG, ffhq=FFHQDiffusionModel.MODEL_CONFIG),
                  imagenet_parent=str(args.imagenet_parent or manifest['imagenet']['root']),
                  software={name: metadata.version(name) for name in
                            ('torch','torchvision','lpips','scikit-image','numpy','Pillow','PyWavelets',
                             *extra_packages)})
    shutil.copyfile(card, root/'experiment_card.md')
    first_case = cells[0]['cases'][0]
    gates['metrics'] = p0.metric_gate(load_image_as_tensor(first_case['image']))
    gates['cpu_observations'] = {}
    for cell in cells:
        kernel = load_kernel(cell['kernel'])
        qualify = cell['cases'] if cell['dataset'] == 'imagenet' else cell['cases'][:1]
        for case in qualify:
            execution['active_case'] = case['key']
            record = gates['cpu_observations'][case['key']] = dict(status='running', ledger={})
            try:
                truth = load_image_as_tensor(case['image'])
                with precision('LEGACY_IEEE'):
                    if cell['dataset'] == 'imagenet':
                        op = p0.operator(case, 'cpu', size=truth.shape[-1], kernel=kernel)
                        with operator_ledger(op, record['ledger']):
                            if imagenet_observer is None:
                                payload, obs, gate = p0.observation(case, truth, op=op)
                            else:
                                payload, obs, gate = imagenet_observer(case, truth, op=op)
                        record.update(gate, operator_gate_status=gate['status'])
                        if imagenet_observer is not None and case.get('frozen_y_archive'):
                            store_observation(root, case, payload, obs)
                        else:
                            freeze_imagenet_observation(root, case, payload, obs, Path(config['imagenet_parent']))
                    else:
                        archived = case.get('archived_observation')
                        mask = None
                        if archived and Path(archived['path']).is_file() and case['task'] == 'inpainting':
                            location = file_id(archived['path'], archived['sha256'])['path']
                            mask = torch.load(location, map_location='cpu', weights_only=True)['mask']
                        op = runtime.make_operator(case, 'cpu', mask=mask, kernel=kernel)
                        exact = getattr(op, 'base', op)
                        with operator_ledger(exact, record['ledger']):
                            gate = p0.operator_gate(exact, truth)
                        record.update(gate, operator_gate_status=gate['status'])
            except BaseException:
                record.update(status='failed', cost_is_lower_bound=True)
                raise
            finally:
                protocol.write(root/'gate.json', gates)
        for case in cell['cases']:
            frozen = case.get('archived_observation')
            if frozen and Path(frozen['path']).is_file():
                file_id(frozen['path'], frozen['sha256'])
    execution['active_case'] = None
    save(root/'resolved_config.json', config)


def sampler_adapter(cell, case, cfg, parent_prefix):
    return runtime.PresetCase(cell, case, Anchor(**cfg['anchor']), parent_prefix)


def verify_budget(rows, total):
    require(len(rows) == 20 and total['forwards'] == total['forward_attempts'] == 7200 and
            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == 240 and
            total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0, 'Anchored preset budget differs')


def imagenet_artifacts(root, case):
    """Read the completed P0 run metadata only when it exists."""
    if not root.exists():
        return {}
    config_file = root/'resolved_config.json'
    status_file = root/'status.json'
    for path in (config_file, status_file):
        require(path.is_file(), f'Missing A161 P0 parent metadata: {path}')
    cfg = protocol.read(config_file)
    require(cfg.get('code', {}).get('commit') == 'e87e714d248b6ecb9594c745416c5fe967f31570' and
            protocol.read(status_file).get('status') == 'complete', 'ImageNet P0 parent identity differs')
    require(isinstance(cfg.get('cases'), list), f'Missing A161 P0 case list in {config_file}')
    matches = [item for item in cfg['cases'] if item.get('key') == case['key']]
    require(len(matches) == 1, f'Expected one A161 P0 parent case {case["key"]} in {config_file}, found {len(matches)}')
    row = matches[0]
    require(all(row.get(k) == case[k] for k in ('image_sha256', 'seed', 'measurement_seed', 'sigma')),
            f'A161 P0 parent case identity differs for {case["key"]}')
    found = {}
    parent_observation = row.get('observation', {})
    names = ('y', 'mean', 'standard_noise', 'mask')
    if any(name in parent_observation for name in names):
        require(all(name in parent_observation for name in names), 'Incomplete ImageNet P0 tensor fingerprints')
        found['observation_fingerprints'] = {name: parent_observation[name] for name in names}
        found['fingerprint_source'] = file_id(config_file)
    path = root/'observations'/(case['key'] + '.pt')
    if path.is_file() and parent_observation.get('artifact', {}).get('sha256'):
        found['observation'] = file_id(path, parent_observation['artifact']['sha256'])
    folder = root/'cases'/case['key']
    if (folder/'run.json').is_file() and (folder/'prefix.pt').is_file():
        previous = protocol.read(folder/'run.json')
        require(previous['status'] == 'complete' and previous['case'] == row, 'A161 P0 parent prefix identity differs')
        found['prefix'] = file_id(folder/'prefix.pt', previous['artifacts']['prefix.pt'])
    return found


def verify_parent_observation(current, parent):
    for name, expected in parent.get('observation_fingerprints', {}).items():
        require(name in current and current[name] == expected, f'ImageNet P0 parent {name} fingerprint differs')


def replay(first, reference):
    errors = {metric: abs(first[metric] - value) for metric, value in reference.items()}
    return dict(errors=errors, limits=REPLAY_LIMITS,
                passed=all(error <= REPLAY_LIMITS[k] for k, error in errors.items()))


def finish_case(root, cell, row, experiment):
    from PIL import Image
    from utils.metrics import _to_uint8_numpy

    case = row['case']
    if case['image_id'] == cell['cases'][0]['image_id']:
        row['phase'] = 'parent_replay'
        reference = cell['replay'] or ({'scalar': cell['scalar_replay']}
                                     if cell['scalar_replay'] and row['observation']['archive'] else {})
        row['parent_replay'] = {name: replay(row['arms'][name]['metrics'], quality) for name, quality in reference.items()}
        if cell['replay']:
            observation = row['observation']
            if observation['archive']:
                row['replay_scope'] = 'P0 archived observations and fixed first-image metrics'
            elif observation['parent_fingerprints']:
                row['replay_scope'] = 'P0 fingerprint-matched regenerated observation and fixed first-image metrics'
            else:
                row['replay_scope'] = 'fixed first-image metrics after frozen regeneration without parent fingerprints'
        elif reference:
            row['replay_scope'] = 'A154 exact archived observation and fixed first-image scalar metrics'
        else:
            row['replay_scope'] = 'same-state native protocol only; no compatible complete output replay'
        save(root/'cases'/case['key']/'run.json', row)
        require(all(item['passed'] for item in row['parent_replay'].values()), 'Historical first-image replay failed')
        row['phase'] = 'representative'
        representative = root/'representative'
        representative.mkdir(exist_ok=True)
        for name, out in experiment.outputs.items():
            image = representative/f'{cell["name"]}_{case["image_id"]}_{name}.png'
            Image.fromarray(_to_uint8_numpy(out)).save(image)
    row['phase'] = 'complete'


def gate_summary(gates):
    results = {}
    for key, gate in gates.get('target_operator_gates', {}).items():
        repeat = gate.get('sr_repeat', {})
        results[key] = dict(status=gate['status'], cost_is_lower_bound=gate.get('cost_is_lower_bound', False),
                            cpu_target_H_error=gate.get('cpu_observation_relative_error'),
                            exact_adjoint=gate.get('exact_adjoint'), exact_calls=gate.get('exact_calls'),
                            agreement_calls=gate.get('agreement_calls'), observation_calls=gate['observation_calls'],
                            sr_repeat={name: val for name, val in repeat.items() if name in
                                       ('status', 'repeats', 'relative_tolerance', 'maximum_relative_l2', 'costs')})
    return dict(cpu=gates.get('cpu_observations', {}), target=results)


def summary_row(row):
    case = row['case']
    return dict(row, case=case['key'], image=case['image_id'], group=f'{case["dataset"]}_{case["task"]}',
                metrics={name: arm['metrics'] for name, arm in row.get('arms', {}).items()},
                seconds=dict(prefix=row.get('prefix_seconds'),
                             **{name: arm['suffix_seconds'] for name, arm in row.get('arms', {}).items()}))


def paired(rows, candidate, reference):
    import numpy as np

    rng = np.random.default_rng(161)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    result = {}
    for name in METRICS:
        delta = np.array([row['metrics'][candidate][name] - row['metrics'][reference][name] for row in rows])
        oriented = delta if name in ('psnr', 'ssim') else -delta
        worst = int(oriented.argmin())
        result[name] = dict(mean_delta=float(delta.mean()), interval_95=np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist(),
                            wins=int((oriented > 0).sum()), ties=int((oriented == 0).sum()), losses=int((oriented < 0).sum()),
                            worst=dict(image=rows[worst]['image'], delta=float(delta[worst])))
    return result


def describe_trace(rows, arm):
    trace = [point for row in rows for point in row['traces'][arm]]
    return dict(points=len(trace), reasons=dict(Counter(point.get('fallback_reason', point['status']) for point in trace)),
                radius_hits=sum(bool(point.get('radius_hit')) for point in trace),
                fallbacks=sum(point['status'] == 'SCALAR_FALLBACK' for point in trace),
                descriptives={key: [min(values), median(values), max(values)]
                              for key in ('c_q', 'c_g', 'eta', 'relative_displacement', 'proxy_gain')
                              if (values := [point[key] for point in trace if point.get(key) is not None])})


def summarize(root, status, rows, config):
    completed = [row for row in rows if row['status'] == 'complete']
    count_keys = (*runtime.PHYSICAL, 'forwards', 'forward_attempts', 'optimizer_backward_attempts', 'optimizer_backward_completed',
                  'input_vjp_attempts', 'input_jvp_attempts')
    result = dict(status, completed_cases=len(completed), planned_cases=20, groups={},
                  frozen_anchor=config.get('anchor'),
                  study_identity={key: config.get(key) for key in ('code', 'anchor', 'sigma', 'manifest', 'software')},
                  total_experiment_seconds=status['wall_seconds'] + status.get('cpu_preflight_seconds', 0.)
                      if 'wall_seconds' in status else None,
                  sampling_totals={key: sum(count.get(key, 0) for row in rows
                                            for count in row.get('counts', {}).values()) for key in count_keys},
                  failures=[dict(case=row['case'], phase=row['phase'], counts=row.get('counts', {}))
                            for row in rows if row['status'] != 'complete'],
                  offline_operator_calls={key: sum(row.get(phase, {}).get(key, 0) for row in rows
                                                   for phase in ('observation_calls', 'validation_calls'))
                                          for key in ('H', 'Ht', 'physical_vjp', 'backend_H')},
                  configured_per_method=dict(forwards=300, optimizer_backwards=10),
                  configured_per_preset=dict(forwards=7200, optimizer_backwards=240),
                  replay={row['group']: dict(scope=row.get('replay_scope'), values=row.get('parent_replay'))
                          for row in rows if 'replay_scope' in row},
                  gpu_peak_allocated_bytes=max((row.get('gpu_peak_allocated_bytes', 0) for row in rows), default=0),
                  gpu_peak_reserved_bytes=max((row.get('gpu_peak_reserved_bytes', 0) for row in rows), default=0))
    for group in sorted({row['group'] for row in completed}):
        members = [row for row in completed if row['group'] == group]
        anchored = paired(members, 'anchored_K1', 'scalar')
        original = paired(members, 'K1', 'scalar')
        movement = original['psnr']['mean_delta']
        motion_preserved = None if not group.endswith('motion_deblur') or movement <= 0 else anchored['psnr']['mean_delta'] >= .9 * movement
        noninferior = (anchored['psnr']['mean_delta'] >= 0 and anchored['ssim']['mean_delta'] >= 0 and
                       anchored['lpips']['mean_delta'] <= 0)
        complete = len(members) == 10
        trace = {arm: describe_trace(members, arm) for arm in ('K1', 'anchored_K1')}
        all_fallback = trace['anchored_K1']['fallbacks'] == trace['anchored_K1']['points']
        all_tie = all(anchored[metric]['ties'] == len(members) for metric in ('psnr', 'ssim', 'lpips'))
        result['groups'][group] = dict(pairs=len(members), anchored_vs_scalar=anchored, K1_vs_scalar=original,
                                       anchored_vs_K1=paired(members, 'anchored_K1', 'K1'),
                                       quality={arm: {metric: mean(r['metrics'][arm][metric] for r in members) for metric in METRICS} for arm in ARMS},
                                       noninferior_direction=noninferior if complete else None,
                                       superiority_candidate=(noninferior and anchored['psnr']['mean_delta'] >= .1 and
                                                              anchored['psnr']['wins'] >= 7) if complete else None,
                                       motion_preserved=motion_preserved if complete else None,
                                       all_fallback=all_fallback, all_quality_tied=all_tie, trace=trace,
                                       mean_seconds={arm: mean(r['seconds'][arm] for r in members) for arm in ('prefix', *ARMS)},
                                       mean_method_equivalent_seconds={arm: mean(r['seconds']['prefix'] + r['seconds'][arm] for r in members) for arm in ARMS},
                                       median_anchored_K1_time_ratio=median(r['seconds']['anchored_K1'] / r['seconds']['K1'] for r in members),
                                       summed_phase_counts={arm: {key: sum(r['counts'][arm][key] for r in members) for key in count_keys}
                                                            for arm in ('prefix', *ARMS)})
    result['preset_screen'] = screen([result]) if result['status'] == 'complete' else 'incomplete'
    save(root/'summary.json', result)
    (root/'SUMMARY.txt').write_text('A161 scalar-anchored db4 K1 | ' + status['status'] + '\n' +
                                  json.dumps(result, indent=2, allow_nan=False) + '\n')
    with (root/'paired_per_image.csv').open('w', newline='') as stream:
        names = ('case', 'group', 'image', 'observation_sha256', 'observation_origin', 'wall_seconds',
                 *(f'{arm}_{metric}' for arm in ARMS for metric in (*METRICS, 'seconds')),
                 *(f'{arm}_minus_{reference}_{metric}' for arm, reference in (('K1', 'scalar'),
                     ('anchored_K1', 'scalar'), ('anchored_K1', 'K1')) for metric in METRICS))
        writer = csv.writer(stream)
        writer.writerow(names)
        for row in completed:
            writer.writerow([row[k] for k in ('case','group','image')] +
                            [row['observation']['y']['sha256'], row['observation']['origin'], row['wall_seconds']] +
                            [value for arm in ARMS for value in [*(row['metrics'][arm][k] for k in METRICS), row['seconds'][arm]]] +
                            [row['metrics'][arm][k] - row['metrics'][reference][k]
                             for arm, reference in (('K1', 'scalar'), ('anchored_K1', 'scalar'), ('anchored_K1', 'K1')) for k in METRICS])


def screen(reports, joint=False):
    presets = {report['preset'] for report in reports}
    if (joint and (len(reports) != 2 or presets != PRESETS.keys())) or any(report['status'] != 'complete' for report in reports):
        return 'incomplete'
    if any(report['study_identity'] != reports[0]['study_identity'] for report in reports):
        return 'identity_mismatch'
    groups = {key: value for report in reports for key, value in report['groups'].items()}
    expected = {'_'.join(cell) for preset in presets for cell in PRESETS[preset]}
    if groups.keys() != expected or any(group['pairs'] != 10 for group in groups.values()):
        return 'incomplete'
    motion = groups.get('ffhq_motion_deblur')
    if any(group['noninferior_direction'] is False for group in groups.values()) or (
            motion is not None and motion['motion_preserved'] is False):
        return 'failed_quality_screen'
    if motion is not None and motion['motion_preserved'] is None:
        return 'motion_retention_indeterminate'
    if any(group['all_fallback'] or group['all_quality_tied'] for group in groups.values()):
        return 'noninferior_with_indeterminate_direction_benefit'
    return 'passed'


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate the joint gate from two completed A161 summary.json files.')
    parser.add_argument('summaries', nargs=2, type=Path)
    args = parser.parse_args()
    print(screen([protocol.read(path) for path in args.summaries], joint=True))
