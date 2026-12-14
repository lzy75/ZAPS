"""A170 motion ablations on the existing noise-corrected observation proxy."""
import math
from unittest.mock import patch

from utils import equal_nfe_feedback_runtime as closed
from utils import noise_signal_shrink as shrink
from utils.paper_clock_alignment import require

select_original = shrink.select


def select(mode, dot, r2, d2, size, sigma):
    """A157 target selector. The original selector still resolves the ray."""
    row = select_original(dot, r2, d2, size, sigma)
    if mode == "one":
        gamma = max(0., dot) / d2 if row["resolved"] else 0.
        require(math.isfinite(gamma), "Nonfinite unshrunk multiplier")
        row.update(gamma=gamma, weight=1., signal_variance=r2 / size, noise_energy=0.,
                   reason="A117_ONLINE_WITHOUT_SHRINK",
                   predicted_residual=max(0., r2 - 2 * gamma * dot + gamma * gamma * d2))
    else:
        require(mode == "original", "Unknown A157 target")
    return row


def frame_metrics(wave, clean, truth, residual, sigma):
    """Pre-guidance residual and db4 detail MSE of the same Tweedie estimate."""
    import torch

    with torch.no_grad():
        error = wave.analysis(clean.detach() - truth)
        h, w = (n // 2**wave.level for n in error.shape[-2:])
        detail = torch.cat((error[..., :h, w:].reshape(-1), error[..., h:, :].reshape(-1)))
        energy = closed._dot(residual, residual)
        noise = residual.numel() * sigma * sigma
        return dict(measurements=residual.numel(), residual_energy=energy, physical_noise_energy=noise,
                    residual_ratio=energy / noise, hf_coefficients=detail.numel(),
                    hf_detail_mse=closed._dot(detail, detail) / detail.numel())


def ffhq_update(mode, zaps, op, clean, q, residual, alpha, counts, point):
    """Consume the A157 selector inside the actual K1 solve."""
    from utils.equal_nfe_feedback_runtime_r3 import exact_diagonal_with_native_straight_through

    def selector(dot, r2, d2, size, sigma):
        scalar = select(mode, dot, r2, d2, size, sigma)
        point.update(w_t=scalar["weight"], gamma_t=scalar["gamma"],
                     gram=[r2, dot, d2, size, sigma])
        return scalar

    with patch.object(closed.scalar_rule, "select", selector):
        return exact_diagonal_with_native_straight_through(zaps, op, clean, q, residual, alpha, .10, counts)


def depth(zaps, op, clean, q, residual, alpha, sigma, counts, *, cap, pixels):
    """Extend A164 K1 by repeating its exact physical line step on the same subspace."""
    import torch

    require(getattr(op, "_mask_cache", None) is None, "A170 depth requires full observations")
    dot = closed._dot
    scale = alpha.sqrt().clamp(min=1e-8)
    point = dict(cap=cap, pixels=pixels, gradients=0, lines=0, updates=0, step_sizes=[])
    with torch.no_grad():
        base = op.H(clean)

        def response(delta):
            return (op.H(clean + delta / scale) - base).double()

        def analysis(value):
            if pixels:
                return value
            counts["module_dwt_analysis"] += 1
            return zaps.dwt.analysis(value)

        def synthesis(value):
            if pixels:
                return value
            counts["module_dwt_synthesis"] += 1
            return zaps.dwt.synthesis(value)

        r, dr = residual.double(), response(q)
        scalar = shrink.select(dot(r, dr), dot(r, r), dot(dr, dr), r.numel(), sigma)
        coeff = analysis(q)
        support = True if pixels else coeff != 0
        point["support_size"] = coeff.numel() if pixels else support.sum()
        p = scalar["gamma"] * coeff
        delta = synthesis(p * support)
        target = scalar["weight"] * r
        error = response(delta) - target
        loss = .5 * dot(error, error)
        require(math.isfinite(loss), "Nonfinite initial depth proxy")
        point.update(scalar=scalar, proxy=[loss], stop="budget_exhausted")

        for _ in range(cap):
            gradient = analysis(op.transpose(error.to(base.dtype)) / scale) * support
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
