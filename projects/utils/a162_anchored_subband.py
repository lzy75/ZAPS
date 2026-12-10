"""Box-constrained, scalar-anchored db4 scale gains on the native ZAPS ray."""
import math

import numpy as np
from scipy.optimize import lsq_linear

from utils.aligned_diagonal_feedback import subbands
from utils.equal_nfe_feedback_runtime import _dot, _informative
from utils.noise_signal_shrink import select
from utils.paper_clock_alignment import require

BANDS = ('LL3', 'detail3', 'detail2', 'detail1')
RHO = .1
MAX_GAIN_RATIO = 1.5
RTOL = 64 * 2**-23


def scale_groups(shape):
    layout = subbands(*shape[-2:], 3)
    slices = [region for _, region in layout]
    return tuple((label, group) for label, group in zip(BANDS, (slices[:1], slices[1:4], slices[4:7], slices[7:10])))


def select_band(coefficients, regions):
    import torch

    out = torch.zeros_like(coefficients)
    for rows, cols in regions:
        out[..., rows, cols] = coefficients[..., rows, cols]
    return out


def bounded_fit(gram, dot, gamma):
    """Solve for x=d/gamma with a common Gram scale and BVLS on a 4x4 factor."""
    gram = np.asarray(gram, dtype=np.float64)
    dot = np.asarray(dot, dtype=np.float64)
    n = len(BANDS)
    if gram.shape != (n, n) or dot.shape != (n,) or gamma < 0 or not math.isfinite(gamma):
        raise ValueError('Invalid subband system size or scalar anchor')
    if not np.isfinite(gram).all() or not np.isfinite(dot).all():
        return None, 'NONFINITE_GRAM'
    scale = float(np.trace(gram)) / n
    if scale <= 0 or gamma == 0:
        return np.zeros(n), 'ZERO_ANCHOR_OR_RESPONSE'
    # A truly zero column has zero cross-products. Keep it exactly at the scalar.
    active = gram.diagonal() > 0
    hessian = gram[np.ix_(active, active)] / scale + RHO * np.eye(active.sum())
    rhs = (dot[active] / scale) / gamma
    if not np.isfinite(rhs).all() or not np.isfinite(hessian).all():
        return None, 'NONFINITE_SOLVE'
    try:
        factor = np.linalg.cholesky(hessian)
        target = np.linalg.solve(factor, rhs)
        result = lsq_linear(factor.T, target, bounds=(-1., MAX_GAIN_RATIO - 1.),
                            method='bvls', tol=1e-10, max_iter=32)
    except (ValueError, np.linalg.LinAlgError):
        return None, 'ILL_CONDITIONED_SOLVE'
    x = result.x
    gradient = hessian @ x - rhs
    kkt = np.abs(x - np.clip(x - gradient, -1., MAX_GAIN_RATIO - 1.)).max()
    if (not result.success or not np.isfinite(x).all() or kkt > 1e-8 or
            np.any(x < -1.) or np.any(x > MAX_GAIN_RATIO - 1.)):
        return None, 'UNQUALIFIED_SOLVE'
    if .5 * x @ hessian @ x - rhs @ x >= 0.:
        return None, 'NO_PREDICTED_DESCENT'
    displacement = np.zeros(n)
    displacement[active] = gamma * x
    return displacement, 'QUALIFIED'


def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
    """Reuse H(clean) and the full-ray response, spending at most four extra H calls."""
    import torch

    from utils.a161_anchor_runtime import assert_devices

    assert_devices(zaps.device, clean=clean, q=q, residual=residual, alpha=alpha, base=clean_response)
    require(q.dtype == clean.dtype == residual.dtype == clean_response.dtype == torch.float32 and
            zaps.dwt.level == 3 and min(q.shape[-2:]) >= 32 and
            q.shape == clean.shape and residual.shape == clean_response.shape,
            'Subband update needs the native FP32 db4 level-3 layout')
    require(bool(torch.isfinite(q).all()) and float(alpha) > 0 and math.isfinite(float(alpha)),
            'Invalid scalar direction or alpha')

    point = dict(status='SCALAR_FALLBACK', band_H=0, gate_H=0, analysis=0, synthesis=0)
    with torch.no_grad():
        a = alpha.sqrt().clamp(min=1e-8)
        r = _informative(residual, op).double()
        native = _informative(op.H(clean + q / a) - clean_response, op).double()
        scalar = select(_dot(r, native), _dot(r, r), _dot(native, native), r.numel(), sigma)
    gamma = scalar['gamma']
    point['scalar'] = scalar
    anchor = gamma * q  # Preserve the scalar forward and scalar suffix derivative.

    def fallback(reason):
        return anchor, dict(point, reason=reason, gains=[gamma] * len(BANDS)), counts

    if not gamma:
        return fallback('ZERO_ANCHOR')

    with torch.no_grad():
        wave = zaps.dwt
        point['analysis'] += 1
        counts['module_dwt_analysis'] += 1
        coefficients = wave.analysis(q)

        def synthesis(c):
            point['synthesis'] += 1
            counts['module_dwt_synthesis'] += 1
            return wave.synthesis(c)

        groups = scale_groups(q.shape)
        packed = [select_band(coefficients, regions) for _, regions in groups]
        parts = [synthesis(band) for band in packed]
        qnorm = float(q.double().norm())
        reconstruction_error = float((sum(p.double() for p in parts) - q.double()).norm()) / qnorm
        point['reconstruction_relative_l2'] = reconstruction_error if math.isfinite(reconstruction_error) else None
        if not math.isfinite(reconstruction_error) or reconstruction_error > RTOL:
            return fallback('RECONSTRUCTION_GATE')

        detail = []
        for part in parts[1:]:
            point['band_H'] += 1
            detail.append(_informative(op.H(part / a), op).double())
        # Reuse the scalar ray to recover LL3, leaving the budget for actual FP32 checks.
        low = native - sum(detail)
        summation_scale = float(native.norm() + sum(v.norm() for v in detail))
        if not bool(torch.count_nonzero(packed[0])) or float(low.norm()) <= RTOL * summation_scale:
            low.zero_()
        response = torch.stack([low, *detail], dim=1)
        gram = (response.T @ response).cpu().numpy()
        target = scalar['weight'] * r
        error = target - gamma * native
        dot = (response.T @ error).cpu().numpy()
        scale = float(np.trace(gram)) / len(groups)
        if not math.isfinite(scale):
            return fallback('NONFINITE_GRAM')
        point['ridge'] = RHO * scale
        point['response_norms'] = np.sqrt(gram.diagonal()).tolist()
        if scale <= (RTOL * qnorm / float(a))**2:
            return fallback('WEAK_TOTAL_RESPONSE')
        displacement, reason = bounded_fit(gram, dot, gamma)
        if displacement is None:
            return fallback(reason)
        shift = synthesis(sum(float(d) * band for d, band in zip(displacement, packed)))
        candidate = anchor.detach() + shift
        if not bool(torch.isfinite(candidate).all()):
            return fallback('NONFINITE_RECONSTRUCTION')
        if torch.equal(candidate, anchor):
            return fallback('UNCHANGED_CANDIDATE')

        def objective(value):
            point['gate_H'] += 1
            e = _informative(op.H(clean + value / a) - clean_response, op).double() - target
            return .5 * _dot(e, e)

        initial, final = objective(anchor), objective(candidate)
        penalty = point['ridge'] * .5 * float(displacement @ displacement)
        if not all(map(math.isfinite, (initial, final, penalty))):
            return fallback('NONFINITE_OBJECTIVE')
        point.update(proxy_initial=initial, proxy_proposed=final, ridge_penalty=penalty)
        if final >= initial or final + penalty > initial:
            return fallback('MEASURED_PROXY_GATE')
    point.update(status='SUBBAND_ACCEPTED', reason='MEASURED_DESCENT',
                 gains=(gamma + displacement).tolist(), proxy_final=final)
    return candidate + (anchor - anchor.detach()), point, counts
