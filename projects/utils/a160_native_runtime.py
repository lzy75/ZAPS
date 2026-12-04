"""Native sampler entry points and the shared A160 observation-space update."""
from contextlib import contextmanager
import inspect
import math
from pathlib import Path
import textwrap
from unittest.mock import patch

from utils import a156_frozen_scalar_runtime as evidence
from utils import a118_blur_transfer_runtime as physical
from utils import noise_signal_shrink as shrink

a154 = evidence.a154
files, panel, clock = a154.files, a154.panel, a154.clock
parent, native, history, shared = a154.parent, a154.native, a154.history, a154.shared
HOSTS = ('zaps', 'pigdm', 'dps')
TASKS = ('gaussian_deblur', 'motion_deblur', 'inpainting', 'super_resolution')
ARMS = ('BASE', 'OURS')
BUDGETS = {'zaps': (300, 0, 10), 'pigdm': (100, 100, 0), 'dps': (1000, 1000, 0)}
REPO = Path(__file__).resolve().parents[2]


def rng_identity(device):
    import torch

    return evidence.rng_id(torch.get_rng_state(),
                           torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [])


def load_truth(host, path):
    from modules.main_single import load_image_as_tensor

    return (shared.load_image if host == 'pigdm' else load_image_as_tensor)(path)


def mask_of(operator):
    return operator.mask if hasattr(operator, 'mask') else getattr(operator, '_mask_cache', None)


def masked_identity(mask):
    return None if mask is None else evidence.tensor_id(mask)


def observe(op, truth, case):
    import torch

    with torch.no_grad():
        expected = op.H(truth)
        shared.seed(case['measurement_seed'])
        return (expected + case['sigma'] * torch.randn_like(expected)).cpu()


def adjoint_gate(op, sample):
    import torch

    with torch.no_grad():
        generator = torch.Generator(device=sample.device).manual_seed(139000)
        view = panel.parent.ObservedResponse(op)
        x = torch.randn(sample.shape, device=sample.device, generator=generator)
        response = view.H(x)
        y = torch.randn(response.shape, device=sample.device, generator=generator)
        back = view.Ht(y)
        lhs, rhs = physical_dot(response, y), physical_dot(x, back)
    error = abs(lhs - rhs) / max(1., abs(lhs), abs(rhs))
    files.require(math.isfinite(error) and error <= 2e-5, f'A160 physical adjoint gate failed: {error:g}')
    return error


def physical_dot(x, y):
    return float((x.detach().double() * y.detach().double()).sum())


def k1_update(wave, op, counts, trace):
    """One A118 line solve from the native shrinkage anchor, with a measured descent gate."""
    view = panel.parent.ObservedResponse(op)
    adjoint = view.Ht

    def physical_adjoint(observation):
        # The exact SR Resizer transpose internally differentiates H, not the denoiser.
        counts['_physical_adjoint_active'] = True
        try:
            return adjoint(observation)
        finally:
            counts.pop('_physical_adjoint_active')

    view.Ht = physical_adjoint
    solve = physical.refinement(wave, 'A118_DIAGONAL', counts, trace)

    def refine(q, residual, alpha, scalar, t, _clean):
        delta = solve(view, q, residual, alpha, scalar, t)
        scale = math.sqrt(alpha)
        response = view.H(delta / scale)
        counts['refinement_H'] += 1
        error = response.double() - scalar['weight'] * residual.double().reshape_as(response)
        measured = .5 * physical_dot(error, error)
        entry = trace[-1]
        limit = 2e-5 * max(1., entry['proxy_initial'])
        files.require(math.isfinite(measured) and measured <= entry['proxy_initial'] + limit and
                      abs(measured - entry['proxy_final']) <= limit,
                      f'A160 directly evaluated K1 objective differs at t={t}')
        entry.update(omega=scalar['weight'], scalar=dict(scalar), proxy_measured=measured,
                     updates=int(entry['applied_extra_norm'] > 0))
        return delta

    return refine


def zaps_ours_loop(apply):
    from modules.zaps_algorithm import ZAPS

    # Replace only the correction, after native q and the native posterior are formed.
    original = ZAPS._reverse_diffusion
    source = textwrap.dedent(inspect.getsource(original))
    before = 'x = x_uncond + correction'
    after = 'x = x_uncond + apply(self, x0_pred, correction, residual, ab_t, t_curr)'
    files.require(source.count(before) == 1, 'A160 ZAPS native correction interface differs')
    namespace = dict(original.__globals__, apply=apply)
    exec(compile(source.replace(before, after, 1), inspect.getfile(original), 'exec'), namespace)
    return namespace[original.__name__]


def run_zaps(cfg, case, arm, model, op, y, counts):
    import torch
    from modules.zaps_algorithm import ZAPS
    from utils.diag_learning_rate_ablation import set_seed

    trace, state = [], {}
    refine = None

    def update(zaps, clean, q, residual, alpha, t):
        nonlocal refine
        if refine is None:
            refine = k1_update(zaps.dwt, op, counts, trace)
        with torch.no_grad():
            select = evidence.runtime.closed._informative
            r = select(residual.detach(), op).double()
            a = alpha.sqrt().clamp(min=1e-8)
            d = select(op.H(clean.detach() + q.detach() / a) - op.H(clean.detach()), op).double()
            counts['selector_H'] += 2
            scalar = shrink.select(physical_dot(r, d), physical_dot(r, r), physical_dot(d, d),
                                   r.numel(), case['sigma'])
            delta = refine(q.detach(), r, float(alpha), scalar, t, clean.detach())
        return delta + (q - q.detach())

    ours = zaps_ours_loop(update) if arm == 'OURS' else None

    class ObservedZAPS(ZAPS):
        def _reverse_diffusion(self, y, **kwargs):
            if counts['forwards'] == 270:
                entry = clock.snapshot(self, kwargs['init_noise'])
                state['final_epoch'] = {key: evidence.tensor_id(entry[key])
                                        for key in ('initial', 'tau', 'zeta', 'D')}
                state['final_epoch']['rng'] = evidence.rng_id(entry['cpu_rng'], entry['cuda_rng'])
                if ours is not None:
                    return ours(self, y, **kwargs)
            return super()._reverse_diffusion(y, **kwargs)

    set_seed(case['seed'])
    host = ObservedZAPS(model, op, **cfg['sampler'])
    files.require(host.tau.tolist()[::-1] == cfg['grid'], 'A160 ZAPS host grid differs')
    losses = host.optimize(y, verbose=False)
    files.require(host._last_nfe == 300 and len(losses) == 10 and all(map(math.isfinite, losses)),
                  'A160 ZAPS native optimization did not complete ten epochs')
    return host._last_opt_x0.cpu(), state['final_epoch'], trace


def native_adapter(host, task):
    return history.native({'case': {'task': task}}, host)


def run_native(cfg, case, arm, model, wave, op, y, counts, progress):
    host = cfg['host']
    runtime = native_adapter(host, case['task'])
    trace = []
    run = runtime.run
    if arm == 'OURS':
        refine = k1_update(wave, op, counts, trace)
        run = panel.native_instrument(runtime, host, cfg['positions'], (), None, refine)
    if host == 'pigdm':
        output, details = run('A160', model, op, y, case, 'BASE' if arm == 'BASE' else 'SHRINK',
                              counts, size=cfg['size'], progress=progress)
    else:
        output, details = run(model, op, y, case, 'DPS' if arm == 'BASE' else 'SHRINK', cfg['sampler'],
                              REPO / cfg['dps_root'], counts, size=cfg['size'], progress=progress)
    files.require(details['grid'] == cfg['grid'] and [row['t'] for row in details['trace']] == cfg['grid'],
                  'A160 native adapter grid differs')
    scalar = {row['t']: row for row in details['trace'] if 'weight' in row}
    files.require(list(scalar) == (cfg['grid'] if arm == 'OURS' else []) and
                  all((row['omega'], row['gamma']) == (scalar[row['t']]['weight'], scalar[row['t']]['gamma'])
                      for row in trace), 'A160 K1 did not use the original native scalar target')
    return output, history.fingerprint(details, shared.rng(), counts, host), trace


@contextmanager
def counted(model):
    """Measure host-level VJP calls, including completion, independently of native counters."""
    import torch

    grad = torch.autograd.grad
    nesting = 0

    def measure_grad(*args, **kwargs):
        nonlocal nesting
        if count.get('_physical_adjoint_active'):
            key = 'physical_Ht_vjp'
        else:
            key = 'nested_checkpoint_grad' if nesting else 'input_vjp'
        count[f'{key}_calls'] += 1
        nesting += 1
        try:
            result = grad(*args, **kwargs)
            count[f'{key}_completed'] += 1
            return result
        finally:
            nesting -= 1

    def unexpected(*args, **kwargs):
        count['input_jvp_attempts'] += 1
        raise RuntimeError('Unexpected functional VJP/JVP in native A160 adapter')

    with clock.counters(model.model) as count:
        native.initialize_counts(count)
        count.update(input_vjp_calls=0, input_vjp_completed=0, input_jvp_attempts=0,
                     nested_checkpoint_grad_calls=0, nested_checkpoint_grad_completed=0,
                     physical_Ht_vjp_calls=0, physical_Ht_vjp_completed=0, selector_H=0)
        with patch.object(torch.autograd, 'grad', measure_grad), \
                patch.multiple(torch.autograd.functional, vjp=unexpected, jvp=unexpected), \
                patch.multiple(torch.func, vjp=unexpected, jvp=unexpected):
            yield count


def check_budget(cfg, count):
    host = cfg['host']
    f, vjp, backwards = BUDGETS[host]
    panel.count_budget(count, f, backwards, vjp, cfg['grid'] * (10 if host == 'zaps' else 1))
    files.require(count['input_vjp_calls'] == count['input_vjp_completed'] == vjp and
                  count['nested_checkpoint_grad_calls'] == count['nested_checkpoint_grad_completed'],
                  'A160 observed VJP count differs from native ledger')
    physical_vjp = count['refinement_Ht'] if host != 'pigdm' and cfg['task'] == 'super_resolution' else 0
    files.require(count['physical_Ht_vjp_calls'] == count['physical_Ht_vjp_completed'] == physical_vjp,
                  'A160 physical-adjoint VJP count differs from native operator')


def reconstruct(cfg, case, arm, model, wave, y, mask, kernel, counts, progress=None):
    import torch

    host = cfg['host']
    op = parent.operator(host, case, model.device, kernel, counts)
    files.require(masked_identity(mask_of(op)) == mask, 'A160 native observation mask changed')
    entry = {}

    def at_entry(_network, args):
        if counts['forward_attempts'] == 1:
            entry.update(initial=evidence.tensor_id(args[0]), rng=rng_identity(model.device))

    with model.model.register_forward_pre_hook(at_entry):
        if host == 'zaps':
            output, state, trace = run_zaps(cfg, case, arm, model, op, y, counts)
        else:
            output, state, trace = run_native(cfg, case, arm, model, wave, op, y, counts, progress)
    check_budget(cfg, counts)
    files.require(bool(torch.isfinite(output).all()) and output.dtype == torch.float32 and
                  output.shape == (1, 3, cfg['size'], cfg['size']), 'A160 reconstruction shape or values differ')
    files.require([row['t'] for row in trace] == (cfg['positions'] if arm == 'OURS' else []) and
                  all(row['updates'] in (0, 1) for row in trace), 'A160 K1 coverage or depth differs')
    return output, dict(entry=entry, final=rng_identity(model.device), state=state), trace
