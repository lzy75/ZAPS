"""Frozen-input identities and the independent historical reuse checks for A156."""
import hashlib
from importlib import metadata
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from utils import a156_frozen_scalar_runtime as rt

a154, files = rt.a154, rt.files
TASKS = ('gaussian_deblur', 'motion_deblur')
IDS = tuple(f'{index:05d}' for index in range(20, 30))
ORIGINAL_ARMS = ('SCALAR', 'K1')
METRICS = (*a154.METRICS, 'raw_mse')
LIMITS = a154.REPLAY_LIMIT
PARENT = '2a5932525c5933547c374c81c928bffcf9de15f6'
INITIAL_PARENT = '137a5daa90769e964bf3883d2ca7d8871bf9d33c'
PARENT_RETRY = '6dfd4127486fdb9c0fd7f15ea91b4859723321a6'
PROJECTS = Path(__file__).resolve().parents[1]
PARENT_SCRIPT = 'diag_a154_depth_holdout_sr_audit.py'
# A154 hashes transfer.__file__ and transfer.temporal.__file__. The latter
# is A150, which re-exports dependencies used outside its temporal branch.
PARENT_DEPENDENCIES = ('diag_a153_depth_transfer.py', 'diag_a150_guarded_temporal_confirmation.py')
PARENT_SCRIPT_SHA = {
    INITIAL_PARENT: '6ca35885ac35fb081ee2b591b878e9db0ac74a39ea85ff8d155eea4eb5064d76',
    PARENT_RETRY: '50d41932b40f02d399dfe03ea877711d788497d7542eb1b9567c23d15a501e3e',
    PARENT: '50d41932b40f02d399dfe03ea877711d788497d7542eb1b9567c23d15a501e3e',
}
PARENT_TREES = {
    INITIAL_PARENT: '2c63b4e7a195e892e7c37eeae0d5edb9ce5066e4',
    PARENT_RETRY: '034d0b2b95baa9ab4987ae700cbe0db7b8f11536',
    PARENT: 'a3b897d9c21332e5f1eabf4963a45bd138413d65',
}
CASE_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError)


def ref(path):
    return dict(path=str(path), sha256=files.digest(path))


def read_source(path):
    # Bind the parsed record to the actual bytes read, including line endings.
    import json

    data = path.read_bytes()
    return json.loads(data), dict(path=str(path), sha256=hashlib.sha256(data).hexdigest())


def git(*args):
    return subprocess.check_output(('git', '-C', str(PROJECTS.parent), *args), text=True).strip()


def validate_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def qualify_parent_code(report, task, manifest):
    recorded = report['code_sha256']
    manifest['parent_code_record'] = recorded
    required = (PARENT_SCRIPT, *PARENT_DEPENDENCIES)
    codes = {}
    for path, sha in recorded.items():
        name = Path(path).name
        if name in required:
            files.require(name not in codes, f'{task}: ambiguous A154 code hash for {name}')
            codes[name] = sha
    for name in required:
        files.require(name in codes, f'{task}: missing A154 code hash for {name}')
    compatible = [commit for commit, sha in PARENT_SCRIPT_SHA.items() if sha == codes[PARENT_SCRIPT]]
    files.require(compatible, f'{task}: A154 entry code is unrecognized')
    for name in PARENT_DEPENDENCIES:
        files.require(codes[name] == files.digest(PROJECTS / 'utils' / name),
                      f'{task}: A154 dependency code hash differs for {name}')
    manifest['compatible_parent_commits'] = compatible


def frozen_config(folder, task, manifest):
    """The native A154 plan locks the task even when individual runs are absent."""
    report, source = read_source(folder / 'resolved_config.json')
    manifest['resolved_config'] = source
    cfg = report['settings']
    grid = rt.panel.schedule('zaps')[0]
    depths = a154.HOLDOUT['zaps', task]
    files.require((report['experiment'], report['mode'], report['host'], report['task']) ==
                  ('A154', 'holdout', 'zaps', task) and
                  (cfg['experiment'], cfg['host'], cfg['task']) == ('A154', 'zaps', task) and
                  cfg['grid'] == cfg['positions'] == grid and cfg['depths'] == list(depths) and
                  cfg['arms'] == ['SCALAR', *(f'K{k}' for k in depths)] and
                  report['input_sha256'] == cfg['source_sha256'] and task not in a154.transfer.USE_TEMPORAL,
                  f'{task}: A154 frozen settings do not match')
    qualify_parent_code(report, task, manifest)
    cases = cfg['cases']
    files.require(tuple(case['image_id'] for case in cases) == IDS and
                  len({case['image_sha256'] for case in cases}) == len(IDS),
                  f'{task}: A154 holdout order or image uniqueness differs')
    for case in cases:
        image_id = case['image_id']
        index = int(image_id)
        seed = 1000 + index
        files.require(case['task'] == task and case['key'] == f'{task}_{image_id}_n050_s{seed}' and
                      Path(case['image']).name == f'{image_id}.png' and validate_sha(case['image_sha256']) and
                      (case['sigma'], case['seed'], case['measurement_seed'], case['kernel_seed'], case['mask_seed']) ==
                      (.05, seed, seed, 3000 + index, 2001000 + index),
                      f'{task}/{image_id}: A154 seed, task, or signature differs')
    files.require(validate_sha(cfg['checkpoint']['sha256']), f'{task}: missing frozen FFHQ hash')
    if task == 'motion_deblur':
        kernel = Path(cfg['kernel'])
        files.require(kernel.name == 'motion_kernel.npy' and validate_sha(cfg['source_sha256'][str(kernel)]),
                      'A154 A102 motion-kernel identity is missing')
    else:
        files.require(cfg['kernel'] is None, 'A154 Gaussian operator should use its intrinsic kernel')
    return cfg


def qualify_files(cfg, manifest, digests):
    """Check the actual immutable images, denoiser weights and motion kernel."""
    import numpy as np
    from PIL import Image

    def verify(name, expected):
        if name not in digests:
            digests[name] = files.digest(name)
        files.require(digests[name] == expected, f'Frozen input SHA-256 mismatch: {name}')
        return dict(path=name, sha256=expected)

    checkpoint = cfg['checkpoint']
    manifest['checkpoint'] = verify(checkpoint['path'], checkpoint['sha256'])
    manifest['images'] = {}
    for case in cfg['cases']:
        manifest['images'][case['image_id']] = verify(case['image'], case['image_sha256'])
        with Image.open(case['image']) as image:
            files.require(image.format == 'PNG' and image.size == (256, 256),
                          'Wrong frozen PNG format or dimensions: ' + case['image'])
    if cfg['kernel'] is None:
        return None
    name = cfg['kernel']
    manifest['motion_kernel'] = verify(name, cfg['source_sha256'][name])
    plan = Path(name).with_name('plan.json')
    if plan.is_file():
        source, manifest['A102_plan'] = read_source(plan)
        files.require(manifest['A102_plan']['sha256'] == cfg['source_sha256'][str(plan)] and
                      source['experiment'] == rt.runtime.rules.EXPERIMENT and
                      source['motion_kernel_sha256'] == cfg['source_sha256'][name] and
                      source['checkpoint']['sha256'] == checkpoint['sha256'], 'A102 frozen plan differs')
    else:
        manifest['A102_plan_missing'] = str(plan)
    kernel = np.load(name, allow_pickle=False)
    files.require(kernel.shape == (61, 61) and kernel.dtype == np.float32 and np.isfinite(kernel).all(),
                  'Unexpected frozen A102 kernel layout')
    return kernel


def metric_values(row):
    values = {metric: row['raw_mse'] if metric == 'raw_mse' else row['quality'][metric]
              for metric in METRICS}
    files.require(all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                      for value in values.values()), 'Nonfinite or malformed metric record')
    return values


def inspect_summary(folder, cfg, task, gate):
    summary, source = read_source(folder / 'summary.json')
    gate['summary'] = source
    rows = summary['cases']
    keys = [row['case']['key'] for row in rows]
    files.require((summary['experiment'], summary['mode'], summary['host'], summary['task'], summary['status']) ==
                  ('A154', 'holdout', 'zaps', task, 'complete') and
                  keys == [case['key'] for case in cfg['cases']] and summary['group']['images'] == len(IDS) and
                  set(summary['group']['arms']) == set(cfg['arms']) and
                  summary['group']['armed_candidate'] == 'K1' and summary['cost_is_lower_bound'] is False,
                  f'{task}: A154 summary is incomplete or has a different order or arms')
    totals = {key: sum(row['cost'][key] for row in rows) for key in rt.panel.COSTS}
    files.require(summary['cost'] == totals, f'{task}: A154 summary and case cost totals differ')
    return dict(zip(keys, rows))


def inspect_case(folder, cfg, case, summary_row, gate):
    """Qualify metrics and pairing separately from the observation's byte identity."""
    history = {}
    try:
        row, source = read_source(folder / 'run.json')
        gate['run'] = source
        files.require(row['case'] == case and row['status'] == 'complete', 'A154 run identity/status differs')
    except CASE_ERRORS as error:
        gate['errors'].append(str(error))
        return history
    # A valid run can authenticate its observation even if the summary is absent.
    try:
        path = folder / 'observation.pt'
        archived = ref(path)
        gate['archived_observation'] = dict(**archived, registered_sha256=row['artifacts']['observation.pt'])
        files.require(archived['sha256'] == gate['archived_observation']['registered_sha256'],
                      'A154 observation SHA-256 differs')
        history['observation'] = path
    except CASE_ERRORS as error:
        gate['errors'].append(str(error))
    try:
        files.require(row == summary_row and set(row['arms']) == set(cfg['arms']),
                      'A154 run differs from the corresponding complete summary case')
        cost = row['cost']
        expected = 270 + 30 * len(cfg['arms'])
        files.require(cost['forward_attempts'] == cost['forwards'] == expected and
                      cost['optimizer_backward_attempts'] == 9 + len(cfg['arms']) and
                      cost['input_vjp_attempts'] == cost['input_jvp_attempts'] == 0,
                      'A154 actual model budget differs')
        arms = {}
        gate['traces'] = {}
        for arm in ORIGINAL_ARMS:
            run = row['arms'][arm]
            metric_values(run)
            files.require(run['method_nfe'] == 300 and run['input_vjp'] == 0 and
                          math.isfinite(run['full_seconds']) and run['full_seconds'] > 0 and
                          run['timing_status'] in ('shared', 'unknown', 'no_other_pid_sampled'),
                          f'A154 {arm} method or timing metadata differs')
            name = f'{arm}_trace.json'
            trace, trace_ref = read_source(folder / name)
            physical = trace['physical']
            files.require(trace_ref['sha256'] == row['artifacts'][name] and trace['temporal'] == [] and
                          len(physical) == (30 if arm == 'K1' else 0) and
                          all(p['updates'] in (0, 1) for p in physical) and
                          sum(p['updates'] for p in physical) == run['physical_updates'],
                          f'A154 {arm} trace SHA-256, coverage or accepted updates differ')
            gate['traces'][arm] = trace_ref
            arms[arm] = dict(run, source='A154_history', record=source, trace=trace_ref)
        history['arms'] = arms
    except CASE_ERRORS as error:
        gate['errors'].append(str(error))
    return history


def software_environment(torch):
    from guided_diffusion import script_util
    import lpips
    from torchvision.models import AlexNet_Weights
    from utils import metrics

    guided = Path(script_util.__file__).resolve().parent
    backbone = Path(torch.hub.get_dir()) / 'checkpoints' / AlexNet_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
    files.require(backbone.is_file(), f'Existing cached torchvision AlexNet weights required: {backbone}')
    calibration = Path(lpips.__file__).resolve().parent / 'weights/v0.1/alex.pth'
    weights = {'alexnet_backbone': ref(backbone), 'lpips_calibration': ref(calibration)}
    files.require(weights['alexnet_backbone']['sha256'].startswith('7be5be79') and metrics.SSIM_WIN_SIZE == 11,
                  'AlexNet or SSIM configuration differs from A154')
    fn = metrics._get_lpips_fn('alex', torch.device('cpu'))
    effective = {name: rt.tensor_id(value)['sha256'] for name, value in fn.state_dict().items()}
    packages = ('torch', 'torchvision', 'numpy', 'scipy', 'scikit-image', 'lpips', 'PyWavelets', 'Pillow')
    software = dict(python=platform.python_version(), platform=platform.platform(),
                    packages={name: metadata.version(name) for name in packages},
                    torch_threads=[torch.get_num_threads(), torch.get_num_interop_threads()],
                    numerical_env={name: os.environ.get(name) for name in ('MKL_THREADING_LAYER', 'OMP_NUM_THREADS',
                                                                          'MKL_NUM_THREADS', 'CUBLAS_WORKSPACE_CONFIG')},
                    torch_build_sha256=hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
                    guided_diffusion={str(path.relative_to(guided)): files.digest(path)
                                      for path in sorted(guided.rglob('*.py'))},
                    metrics_code_sha256=files.digest(metrics.__file__),
                    lpips_sha256={name: value['sha256'] for name, value in weights.items()},
                    effective_lpips_weights=effective)
    return software, dict(guided_diffusion=str(guided), metrics_code=str(metrics.__file__), lpips_weights=weights,
                          python=str(sys.executable))


def device_environment(torch, gpu, precision):
    command = ('nvidia-smi', '-i', str(gpu), '--query-gpu=uuid,name,driver_version', '--format=csv,noheader')
    uuid, name, driver = (part.strip() for part in subprocess.check_output(command, text=True, timeout=5).split(','))
    device = torch.cuda.get_device_properties(0)
    return dict(uuid=uuid, name=name, cuda_device_name=device.name, driver=driver, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), compute_capability=[device.major, device.minor],
                memory_bytes=device.total_memory, multiprocessors=device.multi_processor_count,
                precision=precision, default_dtype=str(torch.get_default_dtype()))


def historical_environment(evidence_path, task, task_manifest, gate, current):
    """Require contemporaneous evidence bound to the A154 cell, when available."""
    envelope, gate['environment_file'] = read_source(evidence_path)
    item = envelope['tasks'][task]
    files.require(envelope['schema_version'] == 1 and item['commit'] in task_manifest['compatible_parent_commits'] and
                  item['tree'] == PARENT_TREES[item['commit']] and item['tracked_checkout_clean'] is True and
                  item['resolved_config_sha256'] == task_manifest['resolved_config']['sha256'] and
                  item['summary_sha256'] == gate['summary']['sha256'],
                  f'{task}: historical environment evidence belongs to a different A154 cell/version')
    paths = item['captured_evidence']
    files.require(isinstance(paths, list) and bool(paths), f'{task}: missing contemporaneous A154 evidence')
    gate['captured_evidence'] = []
    for source in paths:
        resolved = (evidence_path.parent / source['path']).resolve()
        files.require(resolved != evidence_path.resolve() and files.digest(resolved) == source['sha256'],
                      f'{task}: historical evidence hash differs: {resolved}')
        gate['captured_evidence'].append(dict(path=str(resolved), sha256=source['sha256']))
    recorded = item['environment']
    differences = sorted(key for key in set(recorded) | set(current) if recorded.get(key) != current.get(key))
    gate['environment_comparison'] = dict(historical_commit=item['commit'], differing_fields=differences)
    files.require(not differences, f'{task}: historical environment differs in {differences}')


def load_observation(path):
    import torch

    payload = torch.load(path, map_location='cpu', weights_only=True)
    y = payload['y']
    files.require(payload['mask'] is None and y.dtype == torch.float32 and tuple(y.shape) == (1, 3, 256, 256) and
                  bool(torch.isfinite(y).all()), 'A154 observation dtype, shape, mask or values differ')
    return y


def compare_metrics(new, old):
    current, historical = metric_values(new), metric_values(old)
    delta = {metric: current[metric] - historical[metric] for metric in LIMITS}
    return dict(passed=all(abs(delta[key]) <= limit for key, limit in LIMITS.items()), drift=delta,
                limits=LIMITS, historical=historical, replay=current, reference=old['record'])
