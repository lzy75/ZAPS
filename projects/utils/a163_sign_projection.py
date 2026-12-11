"""One projected K1 step and bounded line search on the A161 physical proxy."""
import math

from utils.a161_anchor_runtime import assert_devices
from utils.equal_nfe_feedback_runtime import _dot, _informative, _observed_tensor
from utils.noise_signal_shrink import select
from utils.paper_clock_alignment import require


def sign_audit(coefficients, value):
    support = coefficients != 0
    reversed_sign = ((coefficients > 0) & (value < 0)) | ((coefficients < 0) & (value > 0))
    support_count = int(support.count_nonzero())
    count = int(reversed_sign.count_nonzero())
    energy = _dot(value, value)
    reversed_energy = _dot(value[reversed_sign], value[reversed_sign])
    return dict(support=support_count, reversals=count,
                reversal_fraction=count / support_count if support_count else None,
                energy=energy, reversed_energy=reversed_energy,
                reversed_energy_fraction=reversed_energy / energy if energy else None,
                outside_support=int(value[~support].count_nonzero()))


def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
    import torch

    assert_devices(zaps.device, clean=clean, native_direction=q, residual=residual,
                   alpha=alpha, clean_response=clean_response)
    require(not hasattr(op, 'base'), 'Route C needs the exact native physical transpose')
    require(float(alpha) > 0 and all(bool(torch.isfinite(tensor).all())
            for tensor in (clean, q, residual, alpha, clean_response)), 'Invalid Route C input')

    grad_enabled = torch.is_grad_enabled()
    point = dict(status='SCALAR_FALLBACK', eta=None, alpha=0., relative_displacement=0.,
                 displacement_norm=0., original_sign=None, projection_sign=None,
                 proxy_initial=None, proxy_final=None, scalar_proxy=None,
                 projected_H=0, candidate_H=0, candidate_synthesis=0, scalar_check_H=0, curvature_H=0)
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
        point.update(scalar=scalar, proxy_initial=initial, proxy_final=scalar_value,
                     scalar_proxy=scalar_value, relative_displacement=0. if p0_energy else None,
                     scalar_check_H=1)

        def fallback(reason):
            point.update(reason=reason, output_sign=sign_audit(c, p0))
            with torch.set_grad_enabled(grad_enabled):
                return gamma * q, point, counts

        full_error = _observed_tensor(error, clean_response, op)
        image_gradient = op.transpose(full_error.to(clean_response.dtype)) / scale
        counts['module_adjoint_actions'] += 1
        counts['module_dwt_analysis'] += 1
        gradient = zaps.dwt.analysis(image_gradient) * support
        numerator = _dot(gradient, gradient)
        if not math.isfinite(numerator):
            return fallback('NONFINITE_GRADIENT')
        if numerator == 0.:
            point['original_sign'] = point['projection_sign'] = sign_audit(c, p0)
            return fallback('ZERO_PROXY_GRADIENT')

        point['curvature_H'] = 1
        gradient_response = secant(synthesize(gradient))
        denominator = _dot(gradient_response, gradient_response)
        if denominator == 0. or not math.isfinite(denominator):
            return fallback('INVALID_K1_RESPONSE')
        eta = numerator / denominator
        if not math.isfinite(eta) or not eta > 0.:
            return fallback('INVALID_K1_ETA')
        point['eta'] = eta
        original = (p0 - eta * gradient) * support
        if not bool(torch.isfinite(original).all()):
            return fallback('NONFINITE_K1_CANDIDATE')
        projected = torch.where(c > 0, original.clamp_min(0),
                                torch.where(c < 0, original.clamp_max(0), torch.zeros_like(original)))
        point.update(original_sign=sign_audit(c, original), projection_sign=sign_audit(c, projected))
        difference = projected.double() - p0.double()
        norm2 = _dot(difference, difference)
        if norm2 == 0.:
            return fallback('ZERO_PROJECTED_DIRECTION')

        # H is linear. Measuring the projected direction directly avoids subtracting
        # two clean-state responses when the projected direction is small.
        point['projected_H'] = 1
        response = _informative(op.H(synthesize(difference.to(p0.dtype)) / scale), op).double()
        curvature, slope = _dot(response, response), _dot(error, response)
        if not all(map(math.isfinite, (curvature, slope))):
            return fallback('NONFINITE_PROJECTED_RESPONSE')
        point.update(projected_response_energy=curvature, projected_slope=slope)
        if curvature == 0.:
            return fallback('ZERO_PROJECTED_RESPONSE')
        if slope >= 0.:
            return fallback('NON_DESCENT_DIRECTION')

        step = 1. if -slope >= curvature else -slope / curvature
        point.update(proposed_alpha=step, predicted_gain=-step * (slope + .5 * step * curvature))
        # A convex combination avoids cancellation at and near alpha=1.
        output = ((1. - step) * p0.double() + step * projected.double()).to(p0.dtype)
        change = output.double() - p0.double()
        change_energy = _dot(change, change)
        if not change_energy:
            return fallback('ROUNDED_TO_ANCHOR')
        audit = sign_audit(c, output)
        if audit['reversals'] or audit['outside_support']:
            return fallback('INFEASIBLE_CANDIDATE')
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
        if not final < min(initial, scalar_value):
            return fallback('MEASURED_PROXY_NOT_DESCENT')
        point.update(status='ROUTE_C_ACCEPTED', reason='MEASURED_DESCENT', output_sign=audit,
                     alpha=step, proxy_final=final, displacement_norm=math.sqrt(change_energy),
                     relative_displacement=math.sqrt(change_energy / p0_energy) if p0_energy else None)
    # Preserve the A162 candidate's scalar host derivative and forward-exact bridge.
    anchor = gamma * q
    return delta + (anchor - anchor.detach()), point, counts
