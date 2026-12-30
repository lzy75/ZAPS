"""Off-clock same-state directions and terminal error projections, without a network."""
import math

import torch

from utils import noise_signal_shrink
from utils.a173.plan import require
from .solver import EPS, closed, covariance, descent, dot, energy

PROBES = (999, 518, 24)


def probe(case):
    return case['image_id'] in ('00000', '00001')


def norm(x):
    return math.sqrt(energy(x))


def angle(x, y):
    scale = norm(x)*norm(y)
    return math.degrees(math.acos(max(-1., min(1., dot(x, y)/scale)))) if scale else None


@torch.no_grad()
def directions(op, wave, t, clean, q, residual, diagonal, alpha, sigma, h, c, objective):
    """Re-evaluate the A171 support and both lines at one already-paid B state."""
    p, root = covariance(diagonal, alpha)
    r = closed._informative(residual, op).double()
    base = op.H(clean)
    a = alpha.sqrt().clamp(min=1e-8)

    def response(delta):
        return closed._informative(op.H(clean + delta/a) - base, op).double()

    d = response(q)
    scalar = noise_signal_shrink.select(dot(r, d), energy(r), energy(d), r.numel(), sigma)
    w, gamma = scalar['weight'], scalar['gamma']
    target = w*r
    coeff = wave.analysis(q)
    support = coeff != 0
    x = gamma*coeff
    anchor = wave.synthesis(x*support)
    err = response(anchor)-target
    f0 = .5*energy(err)
    g = wave.analysis(op.transpose(closed._observed_tensor(err, base, op).float())/a)*support

    def map_value(z):
        fit = closed._informative(op.H(z), op).double() - r
        return .5*(energy(fit) + sigma**2*energy(wave.analysis(z)/root))

    def line(u):
        numerator = dot(g, u)
        curvature = energy(response(wave.synthesis(u)))
        require(numerator >= 0 and math.isfinite(numerator), 'Indefinite audit line')
        eta = numerator/curvature if curvature and numerator else 0.
        new = wave.synthesis((x-eta*u)*support)
        step = new-anchor
        value = .5*energy(response(new)-target)
        descent(f0, value)
        return step, dict(eta=eta, increment=norm(step), delta=norm(new),
                          angle_to_anchor_deg=angle(step, anchor),
                          proxy=value, decrease=f0-value, map=map_value(new/a))

    old, k1 = line(g)
    metric, candidate = line(p*g)
    orth = metric - (dot(metric, old)/energy(old))*old if energy(old) else metric
    direct = map_value(h)
    require(abs(direct-objective) <= 128*EPS*max(1., .5*energy(r)),
            'CG recurrence disagrees with direct MAP audit')
    b = c*h
    return dict(t=t, support=int(support.sum()), w=w, gamma=gamma, anchor_norm=norm(anchor),
                scalar_norm=norm(gamma*q), anchor_roundtrip_error=norm(anchor-gamma*q),
                anchor_proxy=f0, anchor_map=map_value(anchor/a), K1=k1, A=candidate,
                increment_angle_deg=angle(old, metric), orthogonal_norm=norm(orth),
                orthogonal_fraction=norm(orth)/norm(metric) if norm(metric) else None,
                B=dict(map=direct, proxy=.5*energy(response(b)-target), delta=norm(b),
                       angle_to_anchor_deg=angle(b, anchor)), map_zero=.5*energy(r),
                p_quantiles=torch.quantile(p.float(), p.new_tensor([.01,.50,.99])).tolist())


def sr_projection(op, size):
    """Read the exact 1D taps (including repeated mirrored indices) from the CPU Resizer."""
    down = op.down_sample
    axes = {}
    for axis, fov, weights in zip(down.sorted_dims, down.field_of_view, down.weights):
        matrix = torch.zeros(fov.shape[1], size, dtype=torch.float64)
        matrix.scatter_add_(1, fov.T, weights.reshape_as(fov).double().T)
        axes[axis] = matrix
    left, right = axes[2], axes[3]
    pinv = [torch.linalg.solve(m@m.T, m).T for m in (left, right)]
    err = max(float((m@inv-torch.eye(len(m))).abs().max()) for m, inv in zip((left,right), pinv))
    require(err < 1e-10, 'Failed Resizer right inverse')

    def project(x):
        y = op.H(x)
        row = pinv[0] @ y @ pinv[1].T
        null = x-row
        residual = norm(op.H(null))/max(1., norm(y))
        require(residual < 1e-10, 'Failed SR null projection')
        return y, row, null, dict(kind='exact SR row/null', right_inverse_max=err,
            relative_A_null=residual, rank_per_channel=len(left)*len(right))
    return project


def motion_projection(op, size):
    """16-vector symmetric Krylov restriction, never a rank or nullity certificate.

    Evaluate the same zero-padded cross-correlation by linear FFT convolution
    for the CPU iterations. Check the result against actual H and Ht.
    """
    k = op.kernel.double()
    pad = k.size(-1)//2
    shape = (size+2*pad,)*2
    forward, adjoint = (torch.fft.rfft2(kernel, s=shape) for kernel in (k.flip((-2,-1)), k))

    def apply(x, spectrum):
        y = torch.fft.irfft2(torch.fft.rfft2(x, s=shape)*spectrum, s=shape)
        return y[..., pad:pad+size, pad:pad+size]

    def project(x):
        y = apply(x, forward)
        mismatch = max(norm(y-op.H(x)), norm(apply(y, adjoint)-op.transpose(y)))/max(1., norm(x))
        require(mismatch < 1e-10, 'Motion FFT and physical zero-padding disagree')
        basis, normals, u = [], [], x
        for _ in range(16):
            if norm(u) <= 1e-12:
                break
            basis.append(u/norm(u))
            u = apply(apply(basis[-1], forward), adjoint)
            normals.append(u)
            for _ in range(2):
                for q in basis:
                    u = u - dot(q, u)*q
        weak = torch.zeros_like(x)
        errors, values = [], []
        if basis:
            q, aq = (torch.stack(items).flatten(1) for items in (basis, normals))
            small = q@aq.T
            lam, v = torch.linalg.eigh((small+small.T)/2)
            require(float(lam.min()) >= -1e-10, 'Motion normal projection not PSD')
            take = lam <= .05**2
            w = v[:,take].T
            directions = w@q
            weak = (directions.T@(directions@x.flatten())).reshape_as(x)
            values = lam.clamp_min(0).sqrt().tolist()
            errors = (w@aq - lam[take,None]*directions).norm(dim=1).tolist()
        ratio = norm(apply(weak, forward))/max(1e-30, norm(weak))
        require(ratio <= .05 + 1e-9, 'Unverified weak motion component')
        return y, x-weak, weak, dict(kind='motion Ritz strong/weak, rank unknown, no strict null claim',
            threshold=.05, singular_ritz=values, weak_normal_residuals=errors,
            weak_response_ratio=ratio, fft_check=mismatch)
    return project


@torch.no_grad()
def terminal(op, task, truth, payload, outputs):
    """Ground truth enters only here and in the original evaluation."""
    size = truth.size(-1)
    op = op.cpu().double()
    projector = (sr_projection if task == 'super_resolution' else motion_projection)(op, size)
    noise = payload['y'].double() - payload['mean'].double()
    result = {}
    for arm in ('K0', 'K1'):
        image = outputs[arm].double()
        x = image-truth.double()
        y, row, remainder, report = projector(x)
        cross = abs(dot(row, remainder))/max(1., energy(x))
        require(cross < 1e-10, 'Nonorthogonal terminal projection')
        result[arm] = dict(**report, cross=cross, raw_mse=energy(x)/x.numel(),
            clipped_mse=energy(image.clamp(-1.,1.)-truth.double())/x.numel(),
            row_or_strong_mse=energy(row)/x.numel(), null_or_weak_mse=energy(remainder)/x.numel(),
            clean_measurement_mse=energy(y)/y.numel(), noise_alignment=dot(y, noise)/y.numel())
    return result
