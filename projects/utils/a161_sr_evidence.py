"""Frozen replay, physical ceilings, and reporting for A161 ImageNet SR depth."""
import ast
from collections import Counter
from contextlib import contextmanager
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from utils import a161_imagenet as p0
from utils import a161_sr_depth as depth
from utils import diag_a161_paper_table_completion as driver

rules = p0.protocol
require = rules.require
REPORT = p0.PROJECTS / 'reports/20261205_a161_imagenet_sr_depth'
PARENT = 'e87e714d248b6ecb9594c745416c5fe967f31570'
PARENT_RUN = '20261204T130644Z-XEL2t8X5'
PARENT_ROOT = driver.DEFAULT_ROOT / PARENT_RUN / 'p0'
PARENT_SHA = 'd720a61253dc0db31e9fe979b2ad8ae34eb7bba0e77ffd63e3922621bcea6a77'
CARD_SHA = '4d3d5ae869f3f77926382e1ce1664bf5baa9ff526a9ee6c2310fcfe8346c22a0'
P0_ARMS = dict(scalar=p0.ARMS[1], K1=p0.ARMS[2], K2=p0.ARMS[2], K4=p0.ARMS[2])
REPLAY_LIMITS = dict(zip(p0.METRICS, (.002, .0002, .0002, 2e-6)))
REPLAY_VALUES = dict(
    scalar=(22.464813760299563, .6461360454559326, .42354607582092285, .02245379545843615),
    K1=(21.844038008776877, .5902529358863831, .3676643371582031, .025937843700260556))
COMPARISONS = (('K1', 'scalar'), ('K2', 'scalar'), ('K4', 'scalar'), ('K2', 'K1'), ('K4', 'K1'))
PANEL = tuple(f'{i:05d}' for i in range(10))

# (H, Hᵀ, DWT, IDWT). Hᵀ entails one physical VJP and one backend Resizer call.
# Native parent clean/residual + q construction + one terminal loss H per epoch.
BASE = dict(prefix=(279, 270, 270, 270), scalar=(91, 30, 30, 30),
            K1=(181, 60, 90, 120), K2=(181, 60, 90, 120), K4=(181, 60, 90, 120))
# Reuse the parent's support coefficients and scalar image. No extra IDWT in initialization.
CONT_INIT = (3, 1, 1, 0)
CONT_STEP = (2, 1, 1, 1)
# At most one backward Resizer replay per native q Hᵀ. Proxy work is detached.
BWD_BACKEND = dict(prefix=270, scalar=30, K1=30, K2=30, K4=30)
EXACT_GATE = dict(base_H_actions=4, base_adjoint_actions=2, physical_vjp_attempts=4,
                  physical_vjp_completed=4, physical_backend_forwards=7)
REPEAT_GATE = dict(base_H_actions=0, base_adjoint_actions=4, physical_vjp_attempts=4,
                   physical_vjp_completed=4, physical_backend_forwards=4)


def physical_bound(base, backward=0):
    h, ht, analysis, synthesis = base
    return dict(base_H_actions=h, base_adjoint_actions=ht, physical_vjp_attempts=ht,
                physical_vjp_completed=ht, physical_backend_forwards=h+ht+backward,
                dwt_analysis=analysis, dwt_synthesis=synthesis)


def budgets():
    bounds = {part: physical_bound(v, BWD_BACKEND[part]) for part, v in BASE.items()}
    continued = {arm: physical_bound(tuple(depth.STEPS * (init + (k-1)*step)
                  for init, step in zip(CONT_INIT, CONT_STEP))) for arm, k in depth.DEPTH.items() if k > 1}
    per_image = {key: sum(v[key] for v in (*bounds.values(), *continued.values())) for key in depth.PHYSICAL}
    return dict(network=dict(forwards=3900, optimizer_backwards=130, score_input_vjp=0, score_input_jvp=0),
                per_arm_equivalent=dict(forwards=300, optimizer_backwards=10),
                first_replay_included=dict(forwards=330, optimizer_backwards=11),
                independent_replay=dict(forwards=0, optimizer_backwards=0),
                per_image_parent=bounds, per_position_continuation_initialization=physical_bound(CONT_INIT),
                per_position_continuation_attempt=physical_bound(CONT_STEP),
                per_image_continuation=continued,
                panel_continuation={key: 10*sum(v[key] for v in continued.values()) for key in depth.PHYSICAL},
                per_image_optimizer_backward_backend_ceiling=BWD_BACKEND,
                panel_sampling={key:value*10 for key, value in per_image.items()},
                per_image_cpu_validation=EXACT_GATE, per_image_target_exact_gate=EXACT_GATE,
                per_image_target_repeat=REPEAT_GATE)


def limit_counts(actual, limit, label):
    require(all(0 <= actual[key] <= value for key, value in limit.items()),
            f'A161 exceeded {label} physical upper bound: {actual}, ceiling {limit}')


def sum_cost(rows, keys=depth.PHYSICAL):
    return {key: sum(row.get(key, 0) for row in rows) for key in keys}


def validate_phase(name, trace, count, grid):
    prefix = name == 'prefix'
    p0.validate_counts(count, 270 if prefix else 30, 9 if prefix else 1, grid, True)
    require(count['forward_attempts'] == count['forwards'] and count['input_jvp_attempts'] == 0,
            f'A161 {name} network budget mismatch')
    bound = budgets()
    parent = bound['per_image_parent'][name]
    added = bound['per_image_continuation'].get(name, {})
    limit_counts(count, {k: v + added.get(k, 0) for k, v in parent.items()}, name)
    extra = sum_cost([row.get('continuation_physical', {}) for row in trace])
    if added:
        limit_counts(extra, added, f'{name} continuation')
    backward = count['optimizer_backward_physical']
    bw_limit = dict.fromkeys(depth.PHYSICAL, 0)
    bw_limit['physical_backend_forwards'] = BWD_BACKEND[name]
    limit_counts(backward, bw_limit, f'{name} optimizer backward')
    limit_counts({key: count[key] - extra[key] for key in depth.PHYSICAL}, parent, f'{name} parent')
    require(count['physical_backend_forwards'] ==
            count['base_H_actions'] + count['physical_vjp_completed'] + backward['physical_backend_forwards'],
            f'A161 {name} Resizer ledger does not close')
    for row in trace:
        limit_counts(row['parent_physical'], physical_bound((5, 1, 2, 3)), 'parent point')
        if 'continuation_physical' in row:
            init_attempts = len(row['continuation'])
            ceiling = tuple(init + init_attempts * step for init, step in zip(CONT_INIT, CONT_STEP))
            limit_counts(row['continuation_physical'], physical_bound(ceiling), 'continuation point')
    return dict(parent={k: count[k] - extra[k] - backward[k] for k in depth.PHYSICAL},
                continuation=extra, optimizer_backward=backward)


@contextmanager
def validation_counts(op, count):
    """The exact gate intentionally invokes two standalone physical VJPs."""
    import torch

    count.update(dict.fromkeys(EXACT_GATE, 0))
    H, transpose, grad = op.H, op.transpose, torch.autograd.grad

    def backend(*_):
        count['physical_backend_forwards'] += 1

    def counted(fn, key):
        def invoke(*args, **kwargs):
            count[key] += 1
            return fn(*args, **kwargs)
        return invoke

    def measured_grad(*args, **kwargs):
        count['physical_vjp_attempts'] += 1
        result = grad(*args, **kwargs)
        count['physical_vjp_completed'] += 1
        return result

    with op.down_sample.register_forward_pre_hook(backend), \
         patch.object(op, 'H', counted(H, 'base_H_actions')), \
         patch.object(op, 'transpose', counted(transpose, 'base_adjoint_actions')), \
         patch.object(torch.autograd, 'grad', measured_grad):
        yield


def replay_baseline():
    source = p0.file_id(REPORT/'parent_summary.txt', PARENT_SHA)
    values = {}
    for line in Path(source['path']).read_text().splitlines():
        identity = 'A161 P0 ARM imagenet_super_resolution_00000_s1000 '
        if line.startswith(identity):
            p0_arm, metrics = line[len(identity):].split(' ', 1)
            for arm in ('scalar', 'K1'):
                if p0_arm == P0_ARMS[arm]:
                    require(arm not in values, f'Duplicate frozen replay metrics for {arm}')
                    values[arm] = ast.literal_eval(metrics)
    require(values == {arm: dict(zip(p0.METRICS, vector)) for arm, vector in REPLAY_VALUES.items()},
            'Frozen first-image P0 replay values differ')
    return dict(source=source, values=values, absolute_limits=REPLAY_LIMITS)


def replay_gate(arms, baseline):
    report = dict(status='failed', archive=baseline['source'], arms={})
    for arm in ('scalar', 'K1'):
        quality = arms.get(arm, {}).get('metrics', {})
        parent = baseline['values'][arm]
        tests = {}
        for key, limit in REPLAY_LIMITS.items():
            current = quality.get(key)
            delta = abs(current - parent[key]) if current is not None and math.isfinite(current) else None
            tests[key] = dict(parent=parent[key], actual=current if delta is not None else None,
                              absolute_error=delta, absolute_limit=limit,
                              passed=delta is not None and delta <= limit)
        report['arms'][arm] = tests
    if all(row['passed'] for arm in report['arms'].values() for row in arm.values()):
        report['status'] = 'passed'
    return report


def package_identity():
    from importlib.metadata import version

    packages = ('torch', 'torchvision', 'numpy', 'Pillow', 'PyWavelets', 'scikit-image', 'lpips')
    return {name: version(name) for name in packages}


def parent_inventory(root, report):
    """Record parent provenance where the server retains its artifact files."""
    report.update(path=str(root), source='服务器回传', files={}, missing=[])
    for name in ('status.json', 'resolved_config.json', 'gate.json', 'SUMMARY.txt'):
        path = root/name
        if path.is_file():
            report['files'][name] = p0.file_id(path)
        else:
            report['missing'].append(name)
    files = report['files']
    if 'resolved_config.json' in files:
        cfg = rules.read(files['resolved_config.json']['path'])
        require(cfg['code']['commit'] == PARENT and cfg['grid'] == rules.grid() and
                cfg['samplers'][depth.TASK] == p0.config(depth.TASK) and
                cfg['operators'][depth.TASK] == p0.OPERATORS[depth.TASK] and
                cfg['sigma'] == p0.SIGMA, 'P0 recorded configuration differs')
        cohort = tuple(row['image_id'] for row in cfg['cases'] if row['task'] == depth.TASK)
        require(cohort == PANEL, 'P0 recorded cohort differs')
    if 'status.json' in files:
        require(rules.read(root/'status.json')['status'] == 'complete', 'P0 source run is incomplete')
    return report


def parent_case(root, case, report, *, observation_ready=False):
    """Bind each parent file to a digest and compare exact input and protocol identities."""
    case_root = root/'cases'/case['key']
    names = ('run.json', 'prefix.pt', *(f'{P0_ARMS[arm]}{suffix}'
               for arm in ('scalar', 'K1') for suffix in ('_trace.json', '.pt')))
    paths = {name:case_root/name for name in names}
    paths['observation'] = root/'observations'/f'{case["key"]}.pt'
    if not observation_ready:
        report.update(files={}, missing=[], diagnostics={})
        for name, path in paths.items():
            if path.is_file():
                report['files'][name] = p0.file_id(path)
            else:
                report['missing'].append(name)
        report['replay_scope'] = ('metrics_and_output_diagnostics'
                                  if all(f'{P0_ARMS[arm]}.pt' in report['files'] for arm in ('scalar', 'K1'))
                                  else 'metric_level_with_available_artifact_diagnostics')
        return
    files = report['files']
    expected = {}
    if (root/'resolved_config.json').is_file():
        cfg = rules.read(root/'resolved_config.json')
        expected = next((row for row in cfg['cases'] if row['key'] == case['key']), {})
        require(bool(expected), f'Missing P0 case protocol for {case["key"]}')
    if 'run.json' in files:
        row = rules.read(paths['run.json'])
        require(row['status'] == 'complete' and row['case']['key'] == case['key'],
                f'P0 run.json is incomplete or mismatched for {case["key"]}')
        require(not expected or row['case'] == expected, 'P0 case metadata differs from resolved config')
        expected = row['case']
        for name, desc in files.items():
            if name in row['artifacts']:
                require(desc['sha256'] == row['artifacts'][name], f'P0 recorded artifact SHA differs: {name}')
        if case['image_id'] == PANEL[0]:
            require(all(row['arms'][P0_ARMS[arm]]['metrics'] == dict(zip(p0.METRICS, REPLAY_VALUES[arm]))
                        for arm in ('scalar', 'K1')), 'Parent run.json replay metrics differ from frozen archive')
    if expected:
        exact = ('dataset', 'task', 'image_id', 'image_sha256', 'seed', 'measurement_seed', 'mask_seed', 'sigma', 'key')
        require(all(case[key] == expected[key] for key in exact), 'P0 image or seed identity differs')
        for key in ('y', 'mean', 'mask', 'standard_noise'):
            require(case['observation'][key] == expected['observation'][key], f'P0 observation {key} differs')
    if 'observation' in files:
        import torch

        payload = torch.load(paths['observation'], map_location='cpu', weights_only=True)
        require(set(payload) == {'y', 'mean', 'mask', 'standard_noise'}, 'P0 observation schema differs')
        require(all((p0.tensor_id(v) if v is not None else None) == case['observation'][k]
                    for k, v in payload.items()), 'P0 observation tensors differ')


def tensor_diagnostic(reference, actual):
    import torch

    report = dict(parent=p0.tensor_id(reference), replay=p0.tensor_id(actual))
    if reference.shape == actual.shape:
        error = (reference.double() - actual.double()).abs()
        absolute = float(error.max()) if error.numel() else 0.
        relative = float(error.norm() / reference.double().norm().clamp_min(1e-30))
        report.update(exact=bool(torch.equal(reference, actual)),
                      max_absolute=absolute if math.isfinite(absolute) else None,
                      relative_l2=relative if math.isfinite(relative) else None)
    return report


def tree_diagnostic(reference, actual):
    """Compare parent prefix tensors (including optimizer and RNG) by leaf."""
    import torch

    if isinstance(reference, torch.Tensor) and isinstance(actual, torch.Tensor):
        return tensor_diagnostic(reference, actual)
    if isinstance(reference, dict) and isinstance(actual, dict) and reference.keys() == actual.keys():
        return {str(key): tree_diagnostic(value, actual[key]) for key, value in reference.items()}
    if isinstance(reference, (list, tuple)) and isinstance(actual, (list, tuple)) and len(reference) == len(actual):
        return [tree_diagnostic(first, second) for first, second in zip(reference, actual)]
    scalar = (str, int, float, bool, type(None))
    return dict(exact=type(reference) is type(actual) and isinstance(reference, scalar) and reference == actual,
                parent_type=type(reference).__name__, replay_type=type(actual).__name__)


def parent_diagnostics(parent, name, value, arm=None):
    """Parent floating-point differences are diagnostics, with discrete protocol gates."""
    files = parent['files']
    if name not in files:
        return
    path = files[name]['path']
    p0.file_id(path, files[name]['sha256'])
    diagnostic = parent['diagnostics']
    if arm is None or name.endswith('.pt'):
        import torch

        reference = torch.load(path, map_location='cpu', weights_only=True)
        if arm is None:
            require(reference['entry']['tau'].tolist() == value['entry']['tau'].tolist(), 'P0 prefix grid differs')
            diagnostic[name] = tree_diagnostic(reference, value)
        else:
            diagnostic[name] = tensor_diagnostic(reference, value)
        return

    reference = rules.read(path)
    require(len(reference) == len(value), f'P0 {arm} trace length differs')
    result = diagnostic[name] = []
    for a, b in zip(reference, value):
        discrete = ('step', 't', 'next_t', 'status')
        scalar_discrete = ('resolved', 'reason', 'noise_energy')
        branches = ('weight', 'gamma', 'signal_variance', 'residual_response_dot')
        errors = [key for key in discrete if a[key] != b[key]]
        errors.extend(key for key in scalar_discrete if a['scalar'][key] != b['scalar'][key])
        errors.extend(f'{key}_positive' for key in branches if (a['scalar'][key] > 0) != (b['scalar'][key] > 0))
        result.append(dict(step=b['step'], discrete_mismatches=errors,
                           differences={k: b[k] - a[k] for k in a.keys() & b.keys() if
                                        k not in discrete and type(a[k]) in (int, float)},
                           scalar_differences={k: b['scalar'][k] - a['scalar'][k] for k in a['scalar']
                                               if k not in scalar_discrete and type(a['scalar'][k]) in (int, float)}))
    require(not any(row['discrete_mismatches'] for row in result), f'P0 {arm} trace branches differ')


def coverage(rows):
    """Count accepted-depth coverage and distinct stop paths at each fixed position."""
    return dict(points=len(rows), parent_attempted=sum(row['parent_attempted'] for row in rows),
                accepted=sum(row['accepted'] for row in rows),
                parent_fallback=sum(row.get('parent_status') in ('ZERO_PROXY_GRADIENT', 'ZERO_PROXY_CURVATURE')
                                    for row in rows),
                parent_fallback_reasons=dict(Counter(row['parent_status'] for row in rows if
                    row.get('parent_status') in ('ZERO_PROXY_GRADIENT', 'ZERO_PROXY_CURVATURE'))),
                stops=dict(Counter(row.get('stop', 'incomplete') for row in rows)),
                continuation_attempted=sum(len(row['continuation']) for row in rows),
                line_search_attempted=sum(trial['status'] in ('line_search', 'accepted')
                                          for row in rows for trial in row['continuation']),
                rejected_line_search=sum(trial['status'] == 'line_search'
                                         for row in rows for trial in row['continuation']),
                reached={str(k):sum(row['accepted'] >= k for row in rows) for k in (2, 3, 4)})


def report(root, rows, complete):
    absolute, paired = [], []
    for row in rows:
        case = row['case']
        identity = dict(image_id=case['image_id'], image_sha256=case['image_sha256'],
                        observation_sha256=case['observation']['y']['sha256'])
        for arm, data in row['arms'].items():
            absolute.append(dict(**identity, arm=arm, **data['metrics'],
                                 observation_mse=data['observation_mse'], accepted=data['accepted'],
                                 device_uuid=row.get('device_uuid'), timing_status=row.get('timing_status'),
                                 **data['timing']))
        for arm, ref in COMPARISONS:
            if not {arm, ref} <= row['arms'].keys():
                continue
            a, b = (row['arms'][name] for name in (arm, ref))
            paired.append(dict(**identity, candidate=arm, reference=ref,
                               **{key:a['metrics'][key] - b['metrics'][key] for key in p0.METRICS},
                               method_seconds=a['timing']['method_equivalent_seconds'] -
                                              b['timing']['method_equivalent_seconds'],
                               suffix_seconds=a['timing']['synchronized_suffix_seconds'] -
                                              b['timing']['synchronized_suffix_seconds']))
    driver.csv_file(root/'absolute.csv', absolute)
    driver.csv_file(root/'paired.csv', paired)
    comparisons = {}
    for arm, ref in COMPARISONS:
        pairs = [row for row in paired if (row['candidate'], row['reference']) == (arm, ref)]
        if pairs:
            result = driver.qualify(pairs)
            if not complete:
                result['passes_joint_quality'] = None
            comparisons[f'{arm}_vs_{ref}'] = dict(**result, images=len(pairs),
                mean_method_seconds_delta=mean(a['method_seconds'] for a in pairs),
                mean_suffix_seconds_delta=mean(a['suffix_seconds'] for a in pairs))
    directional = [row for row in rows if row['status'] == 'complete']
    per_position, by_arm = {}, {}
    for arm in depth.DEPTH:
        tracks = [row['trajectory'][arm] for row in directional]
        by_arm[arm] = coverage([point for track in tracks for point in track])
        per_position[arm] = [dict(step=i, t=rules.grid()[::-1][i], **coverage([track[i] for track in tracks]))
                             for i in range(depth.STEPS)]
    locked = next((k for k in (2, 4) if comparisons.get(f'K{k}_vs_scalar', {}).get('passes_joint_quality')), None)
    separated = {
        arm: dict(positions_accepting_continuation=by_arm[arm]['reached']['2'],
                  positions_with_positive_proxy_drop=sum(
                      any(trial.get('proxy_decrease', 0.) > 0. and trial['accepted']
                          for trial in point['continuation'])
                      for row in directional for point in row['trajectory'][arm]),
                  terminal_output_relative_l2=[dict(image_id=row['case']['image_id'],
                                                     value=row['arms'][arm]['relative_l2_vs_k1'])
                                               for row in directional])
        for arm in ('K2', 'K4')}
    decision = None
    if complete:
        decision = ('lock_smallest_passing_depth_for_independent_confirmation' if locked is not None else
                    'retain_scalar_joint_gate_failed' if any(
                        r['positions_accepting_continuation'] or any(v['value'] > p0.SR_PAIR_RTOL
                            for v in r['terminal_output_relative_l2'])
                        for r in separated.values()) else 'depth_effect_not_observed')
    return dict(comparisons=comparisons, coverage_by_arm=by_arm, coverage_by_position=per_position,
                trajectory_separation=separated, locked_k=locked, decision=decision)
