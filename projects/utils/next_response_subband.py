"""Matched derivative-free response probes at the next actual denoising timestep."""
from functools import partial

import numpy as np

from utils.a162_anchored_subband import BANDS, RTOL, scale_groups, select_band
from utils.equal_nfe_feedback_runtime import _dot, _informative
from utils.paper_clock_alignment import require

POSITIONS = (667, 334, 119)
PROBE_FRACTION = .25
CHECK_FRACTIONS = (1., .5)
EVALS = 1 + 2 * len(BANDS) + len(CHECK_FRACTIONS)
TRUE_ARMS = ('real_scalar', 'real_subband')


def fit_compact(matrix, target):
    """The scalar and band solves share the identical compressed quadratic and box."""
    from scipy.optimize import lsq_linear

    ray = matrix.sum(axis=1)
    energy = float(ray @ ray)
    uniform = float(np.clip(ray @ target / energy, -1., 1.)) if energy else 0.
    scalar = np.full(len(BANDS), uniform)
    if not np.any(matrix) or not np.any(target):
        return scalar, np.zeros(len(BANDS)), 'ZERO_SYSTEM'
    try:
        result = lsq_linear(matrix, target, bounds=(-1., 1.), method='bvls', tol=1e-12)
    except (ValueError, np.linalg.LinAlgError):
        return scalar, np.zeros(len(BANDS)), 'NUMERICAL_FALLBACK'
    if not result.success or not np.isfinite(result.x).all() or np.max(np.abs(result.x)) > 1.:
        return scalar, np.zeros(len(BANDS)), 'NUMERICAL_FALLBACK'
    diagonal = result.x
    # The uniform ray is feasible in the larger box. This also handles solver ties.
    if np.linalg.norm(matrix @ diagonal - target) >= np.linalg.norm(matrix @ scalar - target):
        return scalar, scalar.copy(), 'UNIFORM'
    return scalar, diagonal, 'SUBBAND'


def evaluate(arm, anchor_state, scalar_delta, parts, y, sigma, response, *, posterior):
    """Probe actual F_s and accept a measured decrease against the fixed shrunken target."""
    import torch

    calls = 0

    def checked(state):
        nonlocal calls
        calls += 1
        value = response(state).double()
        require(value.shape == y.shape and bool(value.isfinite().all()), 'Invalid next denoising response')
        return value

    baseline = checked(anchor_state)
    residual = y.double() - baseline
    energy = _dot(residual, residual)
    noise = residual.numel() * sigma * sigma
    weight = max(0., 1. - noise / energy) if energy > 0. else 0.
    target = weight * residual

    columns = []
    for part in parts:
        plus = checked(anchor_state + PROBE_FRACTION * part)
        minus = checked(anchor_state - PROBE_FRACTION * part)
        columns.append((plus - minus) / (2 * PROBE_FRACTION))
    matrix = torch.stack(columns, dim=1)
    basis, triangular = torch.linalg.qr(matrix, mode='reduced')
    projected_target = basis.T @ target
    compact = triangular.cpu().numpy()
    target_cpu = projected_target.cpu().numpy()
    scalar, diagonal, fit_status = fit_compact(compact, target_cpu)
    gains = diagonal if arm == 'real_subband' else scalar

    # A uniform multiplier scales the original image-space ray exactly, without a DWT round trip.
    proposed = (float(gains[0]) * scalar_delta if np.all(gains == gains[0]) else
                sum(float(gain) * part for gain, part in zip(gains, parts)))
    initial = .5 * _dot(target, target)
    applied = 0.
    best = initial
    candidates = []
    for fraction in CHECK_FRACTIONS:
        candidate = scalar_delta + fraction * proposed
        # Match the exact addition ordering of the sampler (posterior + correction).
        error = checked(posterior + candidate) - baseline - target
        loss = .5 * _dot(error, error)
        tolerance = 64 * torch.finfo(scalar_delta.dtype).eps * max(initial, loss, 1e-30)
        if loss < best and loss < initial - tolerance and not torch.equal(candidate, scalar_delta):
            applied, best = fraction, loss
        candidates.append(dict(fraction=fraction, loss=loss, tolerance=tolerance))

    require(calls == EVALS and np.isfinite([initial, best, energy]).all(), 'True-response evaluation ledger differs')
    result = scalar_delta + applied * proposed if applied else scalar_delta
    return result, dict(lookahead_F=calls, noise_energy=noise, response_residual_energy=energy,
                        response_weight=weight, fit_status=fit_status,
                        target_loss_initial=initial, target_loss_final=best,
                        measured_candidates=candidates, applied_fraction=applied,
                        proposed_gain_offsets=gains.tolist(), applied_gain_offsets=(applied * gains).tolist(),
                        projected_scalar_loss=float(.5 * np.linalg.norm(compact @ scalar - target_cpu)**2),
                        projected_subband_loss=float(.5 * np.linalg.norm(compact @ diagonal - target_cpu)**2),
                        relative_displacement=float((result - scalar_delta).double().norm() /
                            scalar_delta.double().norm()) if _dot(scalar_delta, scalar_delta) else 0.)


def update(arm, zaps, y, uncond, delta, t, s, next_index, counts):
    """Retain scalar backward semantics and use the real next model only for the forward choice."""
    import torch

    require(arm in TRUE_ARMS and t in POSITIONS and s >= 0 and zaps.dwt.level == 3, 'Invalid next response state')
    with torch.no_grad():
        native = delta.detach()
        posterior = uncond.detach()
        coefficients = zaps.dwt.analysis(native)
        parts = [zaps.dwt.synthesis(select_band(coefficients, group)) for _, group in scale_groups(native.shape)]
        counts['module_dwt_analysis'] += 1
        counts['module_dwt_synthesis'] += len(parts)
        magnitude = float(native.double().norm())
        error = float((sum(part.double() for part in parts) - native.double()).norm())
        require(error <= RTOL * max(magnitude, 1e-30), 'db4 bands do not reconstruct the scalar correction')
        time_batch = torch.full((y.shape[0],), s, dtype=torch.long, device=y.device)

        def response(state):
            eps = zaps.dm._predict_eps(state, time_batch)
            clean = zaps._tweedie_estimate(state, eps, zaps.dm.alphas_cumprod[s], next_index)
            return _informative(zaps.A.H(clean), zaps.A)

        corrected, trace = evaluate(arm, posterior + native, native, parts, _informative(y, zaps.A),
                                    .05, response, posterior=posterior)
        trace['response_t'] = s
    if not trace['applied_fraction']:
        return delta, trace
    return corrected + (delta - delta.detach()), trace


def policy(arm):
    return partial(update, arm) if arm in TRUE_ARMS else None
