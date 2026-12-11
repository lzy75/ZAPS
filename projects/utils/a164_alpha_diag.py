"""One exact-line-search step in diagonal multiplier alpha space on the A161 physical proxy."""
import math

from utils.a161_anchor_runtime import assert_devices
from utils.equal_nfe_feedback_runtime import _dot, _informative, _observed_tensor
from utils.noise_signal_shrink import select
from utils.paper_clock_alignment import require

C_SCALE_FLOOR = 1e-12
CURVATURE_FLOOR = 1e-24


def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
    import torch

    assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual,
                   alpha=alpha, clean_response=clean_response)
    require(not hasattr(op, 'base'), 'alpha_k1 needs the exact native physical transpose')
    require(float(alpha) > 0 and all(bool(torch.isfinite(tensor).all())
            for tensor in (clean, q, residual, alpha, clean_response)), 'Invalid alpha_k1 input')

    grad_enabled = torch.is_grad_enabled()
    point = dict(status='SCALAR_FALLBACK', eta=None, c_scale=None, descent_dot=0., curvature=None,
                 predicted_gain=None, proxy_initial=None, proxy_final=None, scalar_proxy=None,
                 proposed_proxy=None, proxy_drop=0., relative_proxy_drop=0.,
                 displacement_norm=0., relative_displacement=0.,
                 scalar_check_H=0, curvature_H=0, candidate_synthesis=0, candidate_H=0)
    with torch.no_grad():
        scale = alpha.sqrt().clamp(min=1e-8)
        r = _informative(residual, op).double()

        def secant(image):
            return _informative(op.H(clean + image / scale) - clean_response, op).double()

        def synthesize(value):
            counts['module_dwt_synthesis'] += 1
            return zaps.dwt.synthesis(value)

        native_response = secant(q)
        scalar = select(_dot(r, native_response), _dot(r, r), _dot(native_response, native_response), r.numel(), sigma)
        gamma = scalar['gamma']
        target = scalar['weight'] * r
        scalar_delta = gamma * q.detach()
        counts['module_dwt_analysis'] += 1
        c = zaps.dwt.analysis(q)
        p0 = c * gamma
        support = c != 0
        error = secant(synthesize(p0 * support)) - target
        initial = .5 * _dot(error, error)
        scalar_error = secant(scalar_delta) - target
        scalar_value = .5 * _dot(scalar_error, scalar_error)
        require(math.isfinite(initial) and math.isfinite(scalar_value) and
                all(bool(torch.isfinite(tensor).all()) for tensor in (c, p0, scalar_delta)),
                'Invalid closed scalar anchor; cannot fall back')
        p0_energy = _dot(p0, p0)
        anchor_proxy = min(initial, scalar_value)
        point.update(scalar=scalar, proxy_initial=initial, proxy_final=scalar_value,
                     scalar_proxy=scalar_value, relative_proxy_drop=0. if anchor_proxy > 0. else None,
                     relative_displacement=0. if p0_energy else None, scalar_check_H=1)

        def fallback(reason):
            point.update(reason=reason)
            with torch.set_grad_enabled(grad_enabled):
                return gamma * q, point, counts

        full_error = _observed_tensor(error, clean_response, op)
        image_gradient = op.transpose(full_error.to(clean_response.dtype)) / scale
        counts['module_adjoint_actions'] += 1
        counts['module_dwt_analysis'] += 1
        gradient = zaps.dwt.analysis(image_gradient) * support
        grad_energy = _dot(gradient, gradient)
        if not math.isfinite(grad_energy):
            return fallback('NONFINITE_GRADIENT')
        if grad_energy == 0.:
            return fallback('ZERO_PROXY_GRADIENT')

        c_double = c.detach().double()
        c_max = float(c_double.abs().max()) if c_double.numel() else 0.
        c_scale = max(c_max, C_SCALE_FLOOR)
        point['c_scale'] = c_scale
        c_tilde = c_double / c_scale
        direction_double = (c_tilde * c_tilde) * gradient.detach().double()
        if not bool(torch.isfinite(direction_double).all()):
            return fallback('NONFINITE_DIRECTION')
        direction = direction_double.to(p0.dtype) * support
        if not bool(torch.isfinite(direction).all()):
            return fallback('NONFINITE_DIRECTION')

        descent_dot = _dot(gradient, direction)
        point['descent_dot'] = descent_dot
        if not math.isfinite(descent_dot):
            return fallback('NONFINITE_DESCENT_DOT')
        if descent_dot <= 0.:
            return fallback('NONPOSITIVE_DESCENT')

        # H is linear. Evaluating H(W^T v / sqrt(alpha_bar)) directly avoids secant cancellation.
        point['curvature_H'] = 1
        response = _informative(op.H(synthesize(direction) / scale), op).double()
        curvature = _dot(response, response)
        point['curvature'] = curvature
        if not math.isfinite(curvature):
            return fallback('NONFINITE_CURVATURE')
        if curvature <= CURVATURE_FLOOR:
            return fallback('DEGENERATE_CURVATURE')

        eta = descent_dot / curvature
        if not math.isfinite(eta) or not eta > 0.:
            return fallback('INVALID_ALPHA_ETA')
        point['eta'] = eta
        point['predicted_gain'] = .5 * descent_dot * eta

        output = (p0.double() - eta * direction.double()).to(p0.dtype) * support
        if not bool(torch.isfinite(output).all()):
            return fallback('NONFINITE_CANDIDATE')
        change = output.double() - p0.double()
        change_energy = _dot(change, change)
        if not math.isfinite(change_energy):
            return fallback('NONFINITE_CANDIDATE')
        if change_energy == 0.:
            return fallback('ROUNDED_TO_ANCHOR')

        point['candidate_synthesis'] = 1
        delta = synthesize(output)
        if not bool(torch.isfinite(delta).all()):
            return fallback('NONFINITE_CANDIDATE')
        point['candidate_H'] = 1
        candidate_error = secant(delta) - target
        final = .5 * _dot(candidate_error, candidate_error)
        if not math.isfinite(final):
            return fallback('NONFINITE_CANDIDATE_PROXY')
        point['proposed_proxy'] = final
        if not final < anchor_proxy:
            return fallback('MEASURED_PROXY_NOT_DESCENT')
        proxy_drop = anchor_proxy - final
        point.update(status='ALPHA_K1_ACCEPTED', reason='MEASURED_DESCENT',
                     proxy_final=final, proxy_drop=proxy_drop,
                     relative_proxy_drop=proxy_drop / anchor_proxy if anchor_proxy > 0. else None,
                     displacement_norm=math.sqrt(change_energy),
                     relative_displacement=math.sqrt(change_energy / p0_energy) if p0_energy else None)
    # Preserve the A163/A162 candidate's scalar host derivative and forward-exact bridge.
    anchor = gamma * q
    return delta + (anchor - anchor.detach()), point, counts
