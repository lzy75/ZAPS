"""A161 P0 SR continuation in the original A114 tenth-unroll coordinates."""
from contextlib import contextmanager
import math
from unittest.mock import patch

from utils import a161_imagenet as p0
from utils import equal_nfe_feedback_runtime as closed

ARMS = ('scalar', 'K1', 'K2', 'K4')
DEPTH = dict(K1=1, K2=2, K4=4)
TASK = 'super_resolution'
STEPS = 30
GRAD_RTOL = .01
GRAD_FLOOR = 1e-24
PROXY_RTOL = 128 * p0.FP32_EPS
PHYSICAL = ('base_H_actions', 'base_adjoint_actions', 'physical_vjp_attempts',
            'physical_vjp_completed', 'physical_backend_forwards', 'dwt_analysis', 'dwt_synthesis')
require = p0.protocol.require


def finite(value, message):
    require(math.isfinite(value), message)
    return value


def difference(before, after):
    return {key: after[key] - before[key] for key in PHYSICAL}


@contextmanager
def sampling_counts(model, op):
    """Use the P0 instruments and also attribute work inside optimizer backward."""
    import torch

    with p0.phase_counters(model, op) as count:
        backward = torch.Tensor.backward
        count['optimizer_backward_physical'] = dict.fromkeys(PHYSICAL, 0)

        def measured_backward(*args, **kwargs):
            before = count.copy()
            try:
                return backward(*args, **kwargs)
            finally:
                for key, value in difference(before, count).items():
                    count['optimizer_backward_physical'][key] += value

        with patch.object(torch.Tensor, 'backward', measured_backward):
            yield count


def parent_step(original, z, op, clean, q, residual, alpha, sigma, module):
    """Observe the parent solve without re-executing its wavelets or changing its bridge."""
    from utils import equal_nfe_feedback_runtime_r3 as bridge

    captured = {}
    solve, analysis, synthesis = bridge.r1.exact_adjoint_diagonal, z.dwt.analysis, z.dwt.synthesis

    def retain_physical(*args, **kwargs):
        delta, detail, counts = solve(*args, **kwargs)
        captured['physical'] = delta
        return delta, detail, counts

    def retain_coefficients(value):
        coeff = analysis(value)
        captured.setdefault('coefficients', coeff)
        return coeff

    def retain_scalar(value):
        delta = synthesis(value)
        captured.setdefault('scalar_start', delta)
        return delta

    with patch.object(bridge.r1, 'exact_adjoint_diagonal', retain_physical), \
         patch.object(z.dwt, 'analysis', retain_coefficients), \
         patch.object(z.dwt, 'synthesis', retain_scalar):
        first, detail, module = original(z, op, clean, q, residual, alpha, sigma, module)
    return first, detail, module, captured


def continue_proxy(z, op, clean, q, residual, alpha, detail, captured, steps, row):
    """A153 image-space continuation with the frozen parent support and exact Hᵀ."""
    import torch

    with torch.no_grad():
        scale = alpha.sqrt().clamp(min=1e-8)
        base = op.H(clean)
        weight = detail['scalar']['weight']
        target = weight * closed._informative(residual, op).double()
        support = captured['coefficients'] != 0

        def response(delta):
            return closed._informative(op.H(clean + delta / scale) - base, op).double()

        def gradient(error):
            measurement = closed._observed_tensor(error, base, op)
            return z.dwt.analysis(op.transpose(measurement.to(base.dtype)) / scale) * support

        def energy(value):
            return finite(closed._dot(value, value), 'Nonfinite A161 projected-gradient or response energy')

        delta = captured['physical']
        error = response(delta) - target
        loss = .5 * energy(error)
        parent_loss = detail['proxy_final']
        row.update(recomputed_parent_proxy=loss, start_proxy_difference=abs(loss - parent_loss),
                   start_proxy_tolerance=PROXY_RTOL * max(1., parent_loss))
        require(abs(loss - parent_loss) <= row['start_proxy_tolerance'], 'A161 continuation start proxy differs')
        g0 = math.sqrt(energy(gradient(response(captured['scalar_start']) - target)))
        row['scalar_gradient_norm'] = g0
        if g0 <= GRAD_FLOOR:
            row['stop'] = 'scalar_gradient_degenerate'
            return delta

        for _ in range(1, steps):
            trial = dict(step=row['accepted'] + 1, accepted=False, status='gradient', proxy_before=loss)
            row['continuation'].append(trial)
            g = gradient(error)
            numerator = energy(g)
            relative = math.sqrt(numerator) / g0
            trial['relative_projected_gradient'] = relative
            if relative <= GRAD_RTOL:
                trial['status'] = 'gradient_threshold'
                row['stop'] = 'projected_gradient_tolerance'
                return delta

            trial['status'] = 'line_search'
            direction = z.dwt.synthesis(g)
            curvature = energy(response(direction))
            trial['curvature'] = curvature
            require(curvature > 0, 'A161 continuation curvature must be positive')
            eta = finite(numerator / curvature, 'Nonfinite A161 continuation line-search step')
            require(eta > 0, 'A161 continuation line-search step must be positive')
            candidate = delta - eta * direction
            require(bool(torch.isfinite(candidate).all()), 'Nonfinite A161 continuation correction')
            after = response(candidate) - target
            value = .5 * energy(after)
            norm = math.sqrt(energy(candidate - delta))
            trial.update(eta=eta, proxy_after=value, proxy_decrease=loss-value, update_norm=norm)
            require(value <= loss + PROXY_RTOL * max(1., loss), 'A161 continuation proxy increased')
            trial.update(accepted=True, status='accepted')
            row.update(accepted=row['accepted'] + 1, proxy_final=value)
            delta, error, loss = candidate, after, value
        row['stop'] = 'budget_exhausted'
        return delta


def first_values(clean, q, residual, alpha, physical, bridge, coefficients):
    return dict(clean=clean.detach(), q=q.detach(), residual=residual.detach(), alpha=alpha.detach(),
                physical=physical.detach(), bridge=bridge.detach(), support=coefficients != 0)


def audit_first(reference, candidate):
    """Same entry across depths, preserving branches and measuring FP32 value drift."""
    import torch

    values = {}
    for name, left in reference.items():
        right = candidate[name]
        exact = bool(torch.equal(left, right))
        error = None if name == 'support' else float(
            (left.double() - right.double()).norm() / left.double().norm().clamp_min(1e-30))
        # The true Resizer pullback on CUDA is subject to the P0 FP32 envelope.
        passed = exact if name in ('alpha', 'support') else math.isfinite(error) and error <= p0.SR_PAIR_RTOL
        values[name] = dict(exact=exact, relative_l2=error if error is None or math.isfinite(error) else None, passed=passed,
                            reference=p0.tensor_id(left), candidate=p0.tensor_id(right))
    return dict(status='passed' if all(row['passed'] for row in values.values()) else 'failed',
                relative_l2_tolerance=p0.SR_PAIR_RTOL, values=values)


def direction_hook(original, depth, rows, count, audit):
    """Keep the entire P0 path and add work only after an accepted parent step."""
    import torch

    def apply(z, op, clean, q, residual, alpha, sigma, module):
        row = dict(step=len(rows), accepted=0, parent_attempted=True, continuation=[])
        rows.append(row)
        try:
            before = count.copy()
            try:
                first, detail, module, captured = parent_step(
                    original, z, op, clean, q, residual, alpha, sigma, module)
            finally:
                row['parent_physical'] = difference(before, count)
            accepted = detail['status'] == 'CLOSED_DIAGONAL_ACCEPTED'
            with torch.no_grad():
                norm = closed._norm(captured['physical'] - captured['scalar_start'])
                row.update(parent_status=detail['status'], accepted=int(accepted),
                           proxy_initial=detail['proxy_initial'], proxy_final=detail['proxy_final'],
                           parent_proxy_decrease=detail['proxy_initial']-detail['proxy_final'],
                           parent_update_norm=finite(norm, 'Nonfinite A161 parent update norm'),
                           parent_bridge=detail['autograd_bridge'])
                require(not captured['physical'].requires_grad and first.requires_grad == q.requires_grad and
                        torch.equal(first, captured['physical'] + q - q.detach()),
                        'A161 original bridge forward differs')
                if row['step'] == 0:
                    audit(first_values(clean, q, residual, alpha, captured['physical'], first,
                                       captured['coefficients']), detail)
            if not accepted or depth == 1:
                row['stop'] = 'parent_fallback' if not accepted else 'budget_exhausted'
                return first, detail, module
            before = count.copy()
            try:
                delta = continue_proxy(z, op, clean, q, residual, alpha, detail, captured, depth, row)
            finally:
                row['continuation_physical'] = difference(before, count)
            if row['accepted'] == 1:
                return first, detail, module
            return delta.detach() + (q - q.detach()), detail, module
        except BaseException:
            row['stop'] = 'hard_failure'
            raise

    return apply
