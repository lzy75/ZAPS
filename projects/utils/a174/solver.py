"""B, in the whitened image coordinates. No task or image-dependent policy."""
import math

import torch

from utils import equal_nfe_feedback_runtime as closed
from utils.a173.plan import require

dot = closed._dot
TINY = 1e-24  # A70 response/residual energy rule
EPS = torch.finfo(torch.float32).eps


def energy(x):
    value = dot(x, x)
    require(math.isfinite(value), 'Nonfinite quadratic form')
    return value


def coefficient(ab, t, s):
    a = ab[t]
    require(0 < a < 1 and -1 <= s < t, 'Invalid DDPM clock')
    if s == -1:
        return a.new_tensor(1.)
    b = ab[s]
    require(a < b <= 1, 'Nonmonotone DDPM schedule')
    return b.sqrt() * (1. - a/b) / (1. - a).clamp(min=1e-8)


def covariance(diagonal, alpha):
    p = 1. + (1. - alpha)*diagonal
    require(0 < alpha < 1 and torch.isfinite(p).all() and p.min() > 0, 'P is not SPD')
    return p, ((1. - alpha)*p/p.double().mean().to(p.dtype)).sqrt()


def descent(before, after):
    require(math.isfinite(after) and 0 <= after <= before + 128*EPS*max(1., before),
            'Same-state quadratic increased')


@torch.no_grad()
def solve(op, wave, diagonal, residual, alpha, sigma, counts):
    """CG from zero. Keep Lv by linearity to check J without another forward.

    J = (||Lv-r||^2 + sigma^2 ||v||^2)/2. The factor sigma^2 relative to
    negative log density is constant. Check curvature against its SPD identity.
    """
    require(math.isfinite(sigma) and sigma > 0 and torch.finfo(torch.float32).tiny <= sigma*sigma
            <= torch.finfo(torch.float32).max and
            residual.dtype == diagonal.dtype == torch.float32, 'Need FP32 and positive sigma')
    p, root = covariance(diagonal, alpha)
    r = closed._informative(residual, op)
    mu = sigma**2

    def sqrt_c(x):
        counts['module_dwt_analysis'] += 1
        counts['module_dwt_synthesis'] += 1
        return wave.synthesis(root * wave.analysis(x))

    def adjoint(z):
        counts['module_adjoint_actions'] += 1
        return sqrt_c(op.transpose(closed._observed_tensor(z, residual, op)))

    g = adjoint(r)
    g2 = initial = energy(g)
    direction = g
    v, lv = torch.zeros_like(g), torch.zeros_like(r)
    history, steps, stop = [.5*energy(r)], [], 'budget_exhausted'
    for _ in range(2):
        if g2 <= TINY:
            stop = 'zero_or_tiny_normal_residual'
            break
        ld = closed._informative(op.H(sqrt_c(direction)), op)
        normal = adjoint(ld) + mu*direction
        curvature = dot(direction, normal)
        spd = energy(ld) + mu*energy(direction)
        require(math.isfinite(curvature) and curvature > 0 and spd > 0 and
                abs(curvature-spd) <= 2e-5*spd, 'Invalid CG SPD curvature or adjoint')
        if curvature <= TINY:
            stop = 'tiny_positive_curvature'
            break
        eta = g2/curvature
        require(math.isfinite(eta) and eta > 0, 'Invalid CG step')
        v = v + eta*direction
        lv = lv + eta*ld
        value = .5*(energy(lv-r) + mu*energy(v))
        descent(history[-1], value)
        history.append(value)
        g = g - eta*normal
        new = energy(g)
        steps.append(dict(eta=eta, curvature=curvature, spd=spd, residual2=new))
        direction = g + (new/g2)*direction
        g2 = new
    h = sqrt_c(v)
    point = dict(status='A174_MAP', stop=stop, updates=len(steps), steps=steps,
                 measurements=r.numel(), objective=history, rhs2=initial,
                 normal_relative=math.sqrt(g2/initial) if initial else 0.,
                 p_min=float(p.min()), p_max=float(p.max()), p_mean=float(p.double().mean()),
                 h_norm=math.sqrt(energy(h)))
    return h, point
