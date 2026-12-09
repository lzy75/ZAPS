"""Device validation and physical ledgers for the paired native ZAPS experiment."""
from unittest.mock import patch

from utils import equal_nfe_feedback_runtime as closed
from utils import paper_clock_runtime as clock
from utils import shared_prefix_feedback_runtime as native
from utils.paper_clock_alignment import require


def assert_devices(device, **values):
    import torch

    expected = torch.device(device)
    for name, value in values.items():
        if isinstance(value, torch.nn.Module):
            for relative, tensor in (*value.named_parameters(), *value.named_buffers()):
                assert_devices(expected, **{f'{name}.{relative}': tensor})
        elif isinstance(value, torch.Tensor):
            require(value.device == expected, f'{name} is on {value.device}; expected {expected}')


def assert_operator(op, device):
    # Inpainting's cache is not registered, so Module.to does not move it.
    assert_devices(device, operator=op, mask=getattr(op, '_mask_cache', None))


def make_operator(case, device, mask=None, kernel=None, size=256):
    from utils import a161_imagenet as p0

    task = case['task']
    if case['dataset'] == 'imagenet' or (task == 'inpainting' and mask is not None):
        op = p0.operator(case, device, mask=mask, size=size, kernel=kernel)
    else:
        op = native.make_operator(case, device, size=size, kernel=kernel)
    assert_operator(op, device)
    return op


def check_sampler(zaps, y, initial, optimizer):
    device = zaps.device
    assert_operator(zaps.A, device)
    assert_devices(device, observation=y, initial=initial, zeta=zaps.zeta, D=zaps.D,
                   dwt=zaps.dwt, tau=zaps.tau, alphas=zaps.dm.alphas_cumprod,
                   sqrt_alphas=zaps.dm.sqrt_alphas_cumprod, sqrt_one_minus_alphas=zaps.dm.sqrt_one_minus_alphas_cumprod,
                   network=zaps.dm.model)
    # Default Adam's non-capturable step counter lives on CPU by design.
    for parameter, state in optimizer.state.items():
        assert_devices(device, adam_parameter=parameter)
        assert_devices(device, **{f'adam.{name}': tensor for name, tensor in state.items() if name != 'step'})
        assert_devices('cpu', adam_step=state.get('step'))


def anchored_update(anchoring):
    def update(zaps, op, clean, q, residual, alpha, sigma, counts):
        import torch
        assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual, alpha=alpha)
        require(all(bool(torch.isfinite(tensor).all()) for tensor in (clean, q, residual, alpha)) and float(alpha) > 0,
                'Invalid anchor input; no scalar fallback')
        # The legacy FFHQ mapping is retained in q; only the proxy uses the exact adjoint.
        exact = op.base.transpose if hasattr(op, 'base') else op.transpose
        with patch.object(op, 'transpose', exact):
            delta, detail, counts = closed.diagonal_update(
                zaps, op, clean, q, residual, alpha, sigma, counts, anchoring=anchoring, audit=True)
        assert_devices(zaps.device, correction=delta)
        if anchoring is None:
            detail['autograd_bridge'] = 'closed_forward_native_q_straight_through'
            bridged = delta + q - q.detach()  # Original A161 floating-point operation order.
        else:
            bridged = delta + (q - q.detach())  # Forward-exact, including scalar fallback.
        return bridged, detail, counts
    return update


PHYSICAL = ('H', 'Ht', 'native_mapping', 'backend_H', 'physical_vjp', 'dwt_analysis', 'dwt_synthesis')


PHYSICAL = ('base_H_actions', 'base_adjoint_actions', 'native_mapping_actions',
            'physical_backend_forwards', 'physical_vjp_attempts', 'physical_vjp_completed',
            'dwt_analysis', 'dwt_synthesis')


def check_budget(count, epochs, grid, task, legacy_sr=False, trace=None):
    from collections import Counter

    n = len(grid) * epochs
    diagonal = trace and trace[0]['status'] != 'CLOSED_SCALAR'
    active = Counter(point['status'] for point in trace or [])
    if diagonal:
        anchored = active['ANCHORED_ACCEPTED'] + active['SCALAR_FALLBACK'] == n
        reasons = Counter(point.get('fallback_reason') for point in trace)
        gradient = n - reasons['ZERO_ANCHOR']
        curvature = gradient - active['ZERO_PROXY_GRADIENT'] - reasons['ZERO_PROXY_GRADIENT']
        attempted = curvature - active['ZERO_PROXY_CURVATURE'] - reasons['ZERO_PROXY_CURVATURE'] - reasons['INVALID_SOLVE']
        measured = attempted - sum(reasons[k] for k in ('NONFINITE_CANDIDATE', 'NULL_COORDINATE_CHANGED',
                                                       'TRUST_RADIUS_REJECTED', 'ZERO_IMAGE_ANCHOR'))
        h = 4*n + curvature + measured + epochs
        analysis, synthesis = 2*n + gradient, 2*n + curvature + (0 if anchored else attempted)
    else:
        gradient = 0
        h = (3*n if trace else n) + epochs
        analysis = synthesis = n
    ht = gradient + (0 if legacy_sr else n)
    vjp = ht if task == 'super_resolution' else 0
    replay = n - epochs if task == 'super_resolution' and not legacy_sr else 0
    expected = dict(base_H_actions=h, base_adjoint_actions=ht, native_mapping_actions=n if legacy_sr else 0,
                    dwt_analysis=analysis, dwt_synthesis=synthesis, physical_vjp_attempts=vjp,
                    physical_vjp_completed=vjp,
                    physical_backend_forwards=h+ht+replay if task == 'super_resolution' else 0)
    require(all(count[k] == v for k, v in expected.items()), f'Physical ledger differs: actual={count}, expected={expected}')


def all_exact(tree):
    if isinstance(tree, list):
        return all(map(all_exact, tree))
    if 'exact' in tree:
        return tree['exact']
    return all(map(all_exact, tree.values()))


class PresetCase:
    """Anchoring-specific callbacks for the original P0 sampler."""

    def __init__(self, cell, case, anchor, parent_prefix=None):
        self.anchor = anchor
        self.grid = case['grid']
        self.task = case['task']
        self.sampler = cell['sampler']
        self.legacy = case['dataset'] == 'ffhq' and case['task'] == 'super_resolution'
        self.parent_prefix = parent_prefix
        arms = ('scalar', 'K1', 'anchored_K1')
        order = int(case['image_id']) % len(arms)
        self.arms = arms[order:] + arms[:order]
        self.traces = {}
        self.outputs = {}

    operator = staticmethod(make_operator)
    check_prefix = staticmethod(check_sampler)

    def prefix_ready(self, prefix, counts):
        import torch
        from utils.a161_anchor import audit_tree

        check_budget(counts, 9, self.grid, self.task, self.legacy)
        if self.parent_prefix is not None:
            ref = torch.load(self.parent_prefix, map_location='cpu', weights_only=True)
            return audit_tree(ref, prefix)
        return None

    @staticmethod
    def check_suffix(prefix, y):
        from utils.a161_anchor import audit_tree

        def verify(zaps, observed, initial, opt):
            check_sampler(zaps, observed, initial, opt)
            require(observed is y and all_exact(audit_tree(prefix['entry'], clock.snapshot(zaps, initial))) and
                    all_exact(audit_tree(prefix['optimizer'], opt.state_dict())), 'Shared prefix/Adam/observation/RNG differ')
        return verify

    @staticmethod
    def native_arm(arm):
        return native.rules.ARMS[1] if arm == 'scalar' else native.rules.ARMS[2]

    def diagonal(self, arm):
        return None if arm == 'scalar' else anchored_update(self.anchor if arm == 'anchored_K1' else None)

    def verify_suffix(self, arm, trace, counts, observation):
        from utils import a161_imagenet as p0

        check_budget(counts, 1, self.grid, self.task, self.legacy, trace)
        native_arm = self.native_arm(arm)
        if arm != 'anchored_K1':
            return p0.verify_trace(native_arm, trace, self.grid, observation['effective_measurements'])
        require([pt['t'] for pt in trace] == self.grid and
                [pt['next_t'] for pt in trace] == self.grid[1:] + [-1], 'Anchored suffix grid differs')
        require(all(pt['status'] in ('ANCHORED_ACCEPTED', 'SCALAR_FALLBACK') and
                    pt['scalar']['noise_energy'] == observation['effective_measurements'] * p0.SIGMA * p0.SIGMA
                    for pt in trace), 'Anchored suffix objective or gate status differs')
        return sum(pt['status'] == 'ANCHORED_ACCEPTED' for pt in trace)

    def retain(self, arm, output, trace):
        self.traces[arm] = trace
        self.outputs[arm] = output
