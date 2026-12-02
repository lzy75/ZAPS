"""A156's two targets on the A154 scalar and exact-adjoint K1 suffixes."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import time
from unittest.mock import patch

from utils import diag_a154_depth_holdout_sr_audit as a154
from utils.shared_prefix_feedback_runtime_multinoise import case_sigma

files, clock, panel = a154.files, a154.clock, a154.panel
runtime = a154.zaps
ORIGINAL_SELECT = runtime.scalar_rule.select
ORIGINAL_DIAGONAL = runtime.repaired.exact_diagonal_with_native_straight_through
ARMS = ('original_SCALAR', 'original_K1', 'one_SCALAR', 'one_K1')
COST = ('forward_attempts', 'forwards', 'optimizer_backward_attempts',
        'optimizer_backward_completed', 'input_vjp_attempts', 'input_jvp_attempts',
        'H', 'Ht', 'dwt_analysis', 'dwt_synthesis', 'k1_accepted')


def select_target(mode, dot, r2, d2, count, sigma):
    row = ORIGINAL_SELECT(dot, r2, d2, count, sigma)
    if mode == 'one':
        # A117's exact unshrunk ray, including its degenerate response policy.
        gamma = max(0., dot) / d2 if row['resolved'] else 0.
        files.require(math.isfinite(gamma), 'Nonfinite unshrunk multiplier')
        row.update(gamma=gamma, weight=1., signal_variance=r2 / count, noise_energy=0.,
                   reason='A117_ONLINE_WITHOUT_SHRINK',
                   predicted_residual=max(0., r2 - 2 * gamma * dot + gamma * gamma * d2))
    else:
        files.require(mode == 'original', 'Unknown A156 target')
    return row


def tensor_id(value):
    """Fingerprint dtype, shape and little-endian contiguous tensor values."""
    array = value.detach().cpu().contiguous().numpy()
    canonical = array.astype(array.dtype.newbyteorder('<'), copy=False)
    identity = dict(dtype=str(value.dtype), shape=list(value.shape))
    payload = json.dumps(identity, sort_keys=True).encode() + b'\0'
    return dict(**identity, sha256=hashlib.sha256(payload + canonical.tobytes()).hexdigest())


def rng_id(cpu, cuda):
    return dict(cpu=tensor_id(cpu)['sha256'], cuda=[tensor_id(state)['sha256'] for state in cuda])


def prefix_id(prefix):
    entry = prefix['entry']
    adam = prefix['optimizer']
    tensors = ('initial', 'tau', 'zeta', 'D')
    state = {str(key): {name: tensor_id(value) for name, value in row.items()}
             for key, row in adam['state'].items()}
    return dict(**{key: tensor_id(entry[key]) for key in tensors},
                entry_rng=rng_id(entry['cpu_rng'], entry['cuda_rng']),
                optimizer=dict(state=state, param_groups=adam['param_groups']))


def make_operator(case, device, kernel, counts):
    op = a154.parent.operator('zaps', case, device, kernel)
    original_h, original_ht = op.H, op.transpose
    in_adjoint = False

    def forward(x):
        # A154 Gaussian Ht calls H internally. Count that convolution as Ht.
        if not in_adjoint:
            counts['H'] += 1
        return original_h(x)

    def adjoint(x):
        nonlocal in_adjoint
        counts['Ht'] += 1
        in_adjoint = True
        try:
            return original_ht(x)
        finally:
            in_adjoint = False

    op.H, op.transpose = forward, adjoint
    return op


@contextmanager
def counted_phase(model, record, persist, gpu):
    """Keep partial costs when a phase raises before producing an output."""
    import torch
    from modules.wavelet import OrthogonalDWT2D

    analysis, synthesis = OrthogonalDWT2D.analysis, OrthogonalDWT2D.synthesis

    def counted_analysis(dwt, x):
        counts['dwt_analysis'] += 1
        return analysis(dwt, x)

    def counted_synthesis(dwt, x):
        counts['dwt_synthesis'] += 1
        return synthesis(dwt, x)

    def input_vjp(*_args, **_kwargs):
        counts['input_vjp_attempts'] += 1
        raise RuntimeError('A156 sampler requested an input VJP')

    def input_jvp(*_args, **_kwargs):
        counts['input_jvp_attempts'] += 1
        raise RuntimeError('A156 sampler requested an input JVP')

    started = time.perf_counter()
    samples = []
    try:
        with clock.counters(model.model) as counts:
            counts.update({key: 0 for key in COST if key not in counts})
            record.update(counts=counts, status='running')
            persist()
            sampling = a154.confirmed.gpu_samples(gpu) if gpu is not None else nullcontext(samples)
            with sampling as samples, patch.object(OrthogonalDWT2D, 'analysis', counted_analysis), \
                    patch.object(OrthogonalDWT2D, 'synthesis', counted_synthesis), \
                    patch.object(torch.autograd, 'grad', input_vjp), \
                    patch.multiple(torch.autograd.functional, vjp=input_vjp, jvp=input_jvp), \
                    patch.multiple(torch.func, vjp=input_vjp, jvp=input_jvp):
                yield counts
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    else:
        record['status'] = 'complete'
    finally:
        record.update(wall_seconds=time.perf_counter() - started, gpu_samples=samples,
                      timing_status=a154.confirmed.timing_status(samples))
        persist()


def run_suffix(model, op, y, case, arm, prefix, counts):
    """Install a synchronous selector and inspect the actual thirty A154 calls."""
    import torch

    files.require(arm in ARMS, 'Unknown A156 arm')
    mode, control = arm.split('_')
    selector_rows, boundaries = [], []
    initial = {}

    def select(dot, r2, d2, size, sigma):
        chosen = select_target(mode, dot, r2, d2, size, sigma)
        omega, gamma = chosen['weight'], chosen['gamma']
        selector_rows.append(dict(target_mode=mode, omega=omega, gamma=gamma, sigma=sigma,
                                  measurements=size, residual_energy=r2, response_energy=d2,
                                  residual_response_dot=dot, target_energy=omega * omega * r2,
                                  scalar_proxy=max(0., .5 * (omega * omega * r2 -
                                                            2 * gamma * omega * dot + gamma * gamma * d2))))
        return chosen

    def diagonal(*args):
        result = ORIGINAL_DIAGONAL(*args)
        counts['k1_accepted'] += int(result[1]['status'] == 'CLOSED_DIAGONAL_ACCEPTED')
        return result

    def snapshot_counts():
        return {key: counts[key] for key in COST}

    def before_step(_network, args):
        if not boundaries:
            initial['rng'] = rng_id(torch.get_rng_state(), torch.cuda.get_rng_state_all() if args[0].is_cuda else [])
            initial['noise'] = tensor_id(args[0])
        # The A154 counter's pre-hook has already recorded this call attempt.
        snapshot = snapshot_counts()
        snapshot['forward_attempts'] -= 1
        boundaries.append(snapshot)

    def custom_suffix(*args):
        result = original_suffix(*args)
        boundaries.append(snapshot_counts())
        return result

    original_suffix = runtime._custom_suffix
    upstream = a154.parent.ZAPS_SUFFIXES['SCALAR' if control == 'SCALAR' else 'DIAGONAL']
    with model.model.register_forward_pre_hook(before_step), \
            patch.object(runtime, '_custom_suffix', custom_suffix), \
            patch.object(runtime.scalar_rule, 'select', select), \
            patch.object(runtime.repaired, 'exact_diagonal_with_native_straight_through', diagonal), \
            case_sigma(case['sigma']):
        output, detail = runtime.run_suffix(model, op, y, case, upstream, prefix)

    grid = prefix['entry']['tau'].tolist()[::-1]
    panel.count_budget(counts, 30, 1, 0, grid)
    trace = detail['trace']
    files.require(len(selector_rows) == 30 and len(boundaries) == 31 and
                  [row['t'] for row in trace] == grid and
                  [row['next_t'] for row in trace] == grid[1:] + [-1], 'A156 suffix coverage differs')
    entry = prefix['entry']
    files.require(initial == dict(rng=rng_id(entry['cpu_rng'], entry['cuda_rng']),
                                  noise=tensor_id(entry['initial'])), 'A156 suffix did not start at the shared RNG/noise')
    for index, (target, row) in enumerate(zip(selector_rows, trace)):
        costs = {key: boundaries[index + 1][key] - boundaries[index][key] for key in COST}
        accepted = int(row['status'] == 'CLOSED_DIAGONAL_ACCEPTED')
        files.require(costs['k1_accepted'] == accepted <= int(control == 'K1') and
                      costs['forwards'] == costs['forward_attempts'] == 1 and row['step'] == index and
                      target['sigma'] == case['sigma'] and (mode == 'original' or target['omega'] == 1.) and
                      row['scalar']['gamma'] == target['gamma'] and row['scalar']['weight'] == target['omega'],
                      'A156 step target or budget differs')
        row.update(**target, counts=costs, updates=accepted)
    for name in ('dwt_analysis', 'dwt_synthesis'):
        files.require(counts[name] == 30 + detail['module_counts'][f'module_{name}'],
                      'A156 wavelet accounting differs')
    files.require(counts['Ht'] == 30 + detail['module_counts']['module_adjoint_actions'],
                  'A156 adjoint accounting differs')
    final = detail.pop('final_rng')
    detail.update(entry=initial, final_rng=rng_id(final['cpu'], final['cuda']), output=tensor_id(output))
    # Reject a nonfinite intermediate with the same strict JSON policy as the artifacts.
    json.dumps(detail, allow_nan=False)
    return output, detail
