"""A171 unified noise-aware diagonal depth solver for full and masked observations."""
import math

from utils import equal_nfe_feedback_runtime as closed
from utils import noise_signal_shrink as shrink
from utils.paper_clock_alignment import require


def depth(zaps, op, clean, q, residual, alpha, sigma, counts, *, cap):
    """Repeat A164/A170b exact physical line steps on the Wq != 0 db4 subspace.

    Supports both full observations (e.g. gaussian_deblur, _mask_cache is None)
    and masked observations (e.g. 70% random inpainting, _mask_cache is a binary
    (1, 1, H, W) tensor) via equal_nfe_feedback_runtime._informative and
    _observed_tensor, preserving bit-exact K=1 parity with A161 P0 / A164 / A170b.
    """
    import torch

    require(isinstance(cap, int) and cap >= 1, f"Depth cap must be a positive integer: {cap}")
    dot = closed._dot
    scale = alpha.sqrt().clamp(min=1e-8)
    point = dict(cap=cap, gradients=0, lines=0, updates=0, step_sizes=[])
    with torch.no_grad():
        base = op.H(clean)

        def response(delta):
            return closed._informative(op.H(clean + delta / scale) - base, op).double()

        def analysis(value):
            counts["module_dwt_analysis"] += 1
            return zaps.dwt.analysis(value)

        def synthesis(value):
            counts["module_dwt_synthesis"] += 1
            return zaps.dwt.synthesis(value)

        r = closed._informative(residual, op).double()
        dr = response(q)
        scalar = shrink.select(dot(r, dr), dot(r, r), dot(dr, dr), r.numel(), sigma)
        coeff = analysis(q)
        support = coeff != 0
        point["support_size"] = int(support.sum())
        point["measurements"] = int(r.numel())
        p = scalar["gamma"] * coeff
        delta = synthesis(p * support)
        target = scalar["weight"] * r
        error = response(delta) - target
        loss = .5 * dot(error, error)
        require(math.isfinite(loss), "Nonfinite initial depth proxy")
        point.update(scalar=scalar, proxy=[loss], stop="budget_exhausted")

        for _ in range(cap):
            full_error = closed._observed_tensor(error, base, op)
            gradient = analysis(op.transpose(full_error.to(base.dtype)) / scale) * support
            counts["module_adjoint_actions"] += 1
            point["gradients"] += 1
            numerator = dot(gradient, gradient)
            require(math.isfinite(numerator), "Nonfinite projected gradient")
            if numerator == 0.:
                point["stop"] = "zero_projected_gradient"
                break

            line = response(synthesis(gradient))
            point["lines"] += 1
            curvature = dot(line, line)
            require(math.isfinite(curvature), "Nonfinite projected curvature")
            if curvature == 0.:
                point["stop"] = "zero_curvature"
                break

            eta = numerator / curvature
            candidate = (p - eta * gradient) * support
            proposed = synthesis(candidate)
            new_error = response(proposed) - target
            value = .5 * dot(new_error, new_error)
            tolerance = 128 * torch.finfo(clean.dtype).eps * max(1., loss)
            require(math.isfinite(value) and value <= loss + tolerance, "Depth proxy failed descent gate")
            p, delta, error, loss = candidate, proposed, new_error, value
            point["updates"] += 1
            point["step_sizes"].append(eta)
            point["proxy"].append(loss)
    point.update(status="CLOSED_DEPTH", autograd_bridge="closed_forward_native_q_straight_through")
    return delta + q - q.detach(), point, counts
