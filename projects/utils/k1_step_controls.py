"""Experimental step policies on the original K1 ray, with A164's scalar selector."""
import math

from utils.a161_anchor import Anchor
from utils.a161_anchor_runtime import assert_devices
from utils.equal_nfe_feedback_runtime import _dot, _informative, _observed_tensor
from utils.noise_signal_shrink import select
from utils.paper_clock_alignment import require

RADII = {'radius_050': .50, 'radius_015': .15}
DAMPING = {'ridge_010': .10, 'ridge_100': 1.00}
GATE_RATIO = .25
COMBO = 'radius_050_ridge_010'
LEGACY_COMBO = Anchor(damping=DAMPING['ridge_010'], radius=RADII['radius_050'])
CANDIDATES = (*RADII, *DAMPING, 'gate', COMBO)


def update(arm, zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
    import torch

    require(arm in (*RADII, *DAMPING, 'gate'), f'Unknown K1 policy: {arm}')
    assert_devices(zaps.device, clean=clean, q=q, residual=residual, alpha=alpha, response=clean_response)
    require(not hasattr(op, 'base') and float(alpha) > 0 and
            all(bool(t.isfinite().all()) for t in (clean, q, residual, alpha, clean_response)),
            'K1 step controls require finite inputs and the exact physical transpose')
    point = dict(status='SCALAR_FALLBACK', eta=0., eta_ratio=0., eta_0=None, proxy_gain=0.,
                 c_g=None, c_q=None, curvature_ratio=None, radius_hit=False,
                 damping_lambda=0., noise_gate=None, curvature_gate=None, relative_displacement=0.,
                 anchor_H=0, gradient_Ht=0, curvature_H=0, candidate_H=0, candidate_synthesis=0)
    grad_enabled = torch.is_grad_enabled()
    with torch.no_grad():
        scale = alpha.sqrt().clamp(min=1e-8)
        base = op.H(clean)
        r = _informative(residual, op).double()

        def response(delta):
            return _informative(op.H(clean + delta / scale) - base, op).double()

        def synthesize(coefficients):
            counts['module_dwt_synthesis'] += 1
            return zaps.dwt.synthesis(coefficients)

        def analyze(image):
            counts['module_dwt_analysis'] += 1
            return zaps.dwt.analysis(image)

        d = response(q)
        d2 = _dot(d, d)
        scalar = select(_dot(r, d), _dot(r, r), d2, r.numel(), sigma)
        gamma = scalar['gamma']
        target = scalar['weight'] * r
        anchor = gamma * q.detach()
        remaining = r - gamma * d
        remaining_energy = _dot(remaining, remaining)
        scalar_error = gamma * d - target
        scalar_proxy = .5 * _dot(scalar_error, scalar_error)
        require(math.isfinite(scalar_proxy) and math.isfinite(remaining_energy)
                and bool(anchor.isfinite().all()), 'Invalid scalar anchor')
        point.update(scalar=scalar, remaining_energy=remaining_energy, scalar_proxy=scalar_proxy,
                     proxy_initial=scalar_proxy, proxy_final=scalar_proxy)

        def fallback(reason):
            point.update(reason=reason)
            return anchor, point

        if arm in RADII and _dot(anchor, anchor) == 0.:
            return bridge(fallback('ZERO_IMAGE_ANCHOR'), q, counts, grad_enabled)
        if arm == 'gate':
            point['noise_gate'] = remaining_energy <= scalar['noise_energy']

        c = analyze(q)
        support = c != 0
        p0 = c * gamma
        error = response(synthesize(p0 * support)) - target
        initial = .5 * _dot(error, error)
        observation = _observed_tensor(error, base, op).to(base.dtype)
        gradient = analyze(op.transpose(observation) / scale) * support
        counts['module_adjoint_actions'] += 1
        G = _dot(gradient, gradient)
        point.update(anchor_H=1, gradient_Ht=1, proxy_initial=initial)
        require(math.isfinite(initial) and math.isfinite(G), 'Nonfinite K1 geometry')
        if G == 0.:
            reason = 'NOISE_FLOOR' if point['noise_gate'] else 'ZERO_PROXY_GRADIENT'
            return bridge(fallback(reason), q, counts, grad_enabled)

        v = synthesize(gradient)
        projected = response(v)
        C = _dot(projected, projected)
        point['curvature_H'] = 1
        require(math.isfinite(C), 'Nonfinite K1 curvature')
        q2 = _dot(q, q)
        c_g, c_q = C / G, d2 / q2 if q2 else 0.
        ratio = c_g / c_q if c_q else None
        eta_0 = G / C if C > 0. else None
        require(math.isfinite(c_g) and math.isfinite(c_q) and (ratio is None or math.isfinite(ratio))
                and (eta_0 is None or math.isfinite(eta_0)), 'Nonfinite K1 step')
        point.update(c_g=c_g, c_q=c_q, curvature_ratio=ratio, eta_0=eta_0)
        if arm == 'gate':
            point['curvature_gate'] = ratio is not None and ratio < GATE_RATIO
            noise, weak = point['noise_gate'], point['curvature_gate']
            if noise or weak:
                reason = 'NOISE_FLOOR_AND_WEAK_RESPONSE' if noise and weak else (
                    'NOISE_FLOOR' if noise else 'WEAK_RESPONSE')
                return bridge(fallback(reason), q, counts, grad_enabled)
        if eta_0 is None:
            return bridge(fallback('ZERO_PROXY_CURVATURE'), q, counts, grad_enabled)

        eta = eta_0
        if arm in RADII:
            v2 = _dot(v, v)
            require(v2 > 0. and math.isfinite(v2), 'Invalid image-space K1 direction')
            cap = RADII[arm] * math.sqrt(_dot(anchor, anchor) / v2)
            point['radius_hit'] = cap < eta
            eta = min(eta, cap)
        elif arm in DAMPING:
            damping = DAMPING[arm] * max(c_g, c_q)
            point['damping_lambda'] = damping
            eta = G / (C + damping * G)

        if arm == 'gate':
            # Accepted gate steps reuse the native K1's coefficient synthesis and FP order.
            delta = synthesize((p0 - eta * gradient) * support)
            visible = delta + q.detach() - q.detach()
            point['candidate_synthesis'] = 1
        else:
            delta = anchor - eta * v
            visible = delta
        change2 = _dot(visible - anchor, visible - anchor)
        anchor2 = _dot(anchor, anchor)
        relative = math.sqrt(change2 / anchor2) if anchor2 else None
        if arm in RADII:
            tolerance = 64 * torch.finfo(delta.dtype).eps
            require(relative <= RADII[arm] + tolerance, 'K1 trust radius exceeded')
        final_error = response(visible) - target
        value = .5 * _dot(final_error, final_error)
        tolerance = 128 * torch.finfo(clean.dtype).eps
        require(math.isfinite(value) and value <= initial + tolerance * max(1., initial)
                and value <= scalar_proxy + tolerance * max(1., scalar_proxy),
                'K1 experimental proxy descent check failed')
        point.update(status='STEP_ACCEPTED', reason='ACCEPTED', eta=eta, eta_ratio=eta / eta_0,
                     proxy_final=value, proxy_gain=initial - value,
                     relative_displacement=relative, candidate_H=1)
    if arm == 'gate':
        return delta + q - q.detach(), point, counts
    return delta + (q - q.detach()), point, counts


def bridge(result, q, counts, grad_enabled):
    import torch

    anchor, point = result
    with torch.set_grad_enabled(grad_enabled):
        return anchor + (q - q.detach()), point, counts
