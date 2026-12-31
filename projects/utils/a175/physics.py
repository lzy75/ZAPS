"""Offline FP64 checks. No decisions about the sampler are made here."""
from collections import Counter
import math
from time import monotonic

import torch

from utils.a173.plan import require
from utils.a174.diagnostics import angle, norm, sr_projection
from utils.a174.solver import dot, energy

TOL = 1e-8
LIMIT = 320


class Physical:
    """FP64 CPU actions. A periodic proxy is used ONLY for the motion split."""
    def __init__(self, operator, size):
        self.op = operator.double()
        self.size = size
        self.work = Counter()
        self.sr = hasattr(operator, 'down_sample')
        if self.sr:
            self.down_sample = operator.down_sample
            self.project = sr_projection(self, size)
            self.proof = dict(kind='Resizer mirrored taps and exact adjoint')
        else:
            k = self.op.kernel
            pad = k.shape[-1]//2
            self.pad, self.shape = pad, (size+2*pad,)*2
            self.filters = [torch.fft.rfft2(x, s=self.shape) for x in (k.flip((-1,-2)), k)]
            # Fold the same kernel for a fixed periodic surrogate even in small tests.
            i = torch.arange(k.shape[-1])-pad
            periodic = torch.zeros((size,size), dtype=torch.double)
            periodic.index_put_((i[:,None]%size, i[None,:]%size), k[0,0], accumulate=True)
            self.weak = torch.fft.rfft2(periodic).abs() <= .05
            x = torch.arange(3*size*size,dtype=torch.double).reshape(1,3,size,size).sin()
            err = max(norm(self.H(x)-self.op.H(x)), norm(self.transpose(x)-self.op.transpose(x)))/norm(x)
            self.work.update(native_check_H=1,native_check_Ht=1)
            require(err < 1e-10,'Zero-padded FFT differs from motion H or Ht')
            self.proof = dict(kind='linear zero-padded FFT vs native H and Ht', relative_error=err,
                              weak_basis='periodic DFT |K| <= .05, numerical proxy only, rank unknown')

    def linear(self, x, adjoint):
        p, n = self.pad, self.size
        y = torch.fft.irfft2(torch.fft.rfft2(x,s=self.shape)*self.filters[int(adjoint)],s=self.shape)
        return y[...,p:p+n,p:p+n]

    def H(self,x):
        self.work['H'] += 1
        return self.op.H(x) if self.sr else self.linear(x, False)

    def transpose(self,y):
        self.work['Ht'] += 1
        if self.sr:
            self.work['resizer_physical_vjp'] += 1
            self.work['resizer_internal_forward'] += 1
            return self.op.transpose(y)
        return self.linear(y, True)

    def split(self, error):
        if self.sr:
            measured, high, low, info = self.project(error)
            again = self.project(high)[1]
            fields = ('row_mse','null_mse')
        else:
            def weak(x):
                self.work['periodic_split'] += 1
                return torch.fft.irfft2(torch.fft.rfft2(x)*self.weak,s=x.shape[-2:])
            measured, low = self.H(error), weak(error)
            high = error-low
            again = high-weak(high)
            fields = ('periodic_strong_mse','periodic_weak_mse')
            info = dict(kind=self.proof['weak_basis'],weak_H_ratio=norm(self.H(low))/max(norm(low),1e-30))
        e = energy(error)
        info.update(idempotence=norm(again-high)/max(1.,norm(error)),
                    energy_relative=abs(e-energy(high)-energy(low))/max(1.,e),
                    orthogonality=abs(dot(high,low))/max(1.,e))
        require(max(info[k] for k in ('idempotence','energy_relative','orthogonality')) < 1e-10,
                'Unverified error split')
        return measured, {k:energy(x)/x.numel() for k,x in zip(fields,(high,low))}, info


def reference(op, wave, root, residual, sigma, v2, h2, counts, limit=LIMIT):
    """Solve the SAME whitened normal equations, certifying with a fresh product."""
    start = monotonic()
    r, w, v2, h2 = (x.double() for x in (residual, root, v2, h2))
    mu = sigma**2
    require(mu>0 and torch.isfinite(w).all() and w.min()>0, 'Non-SPD reference')
    def S(x):
        counts['wave_pairs'] += 1
        return wave.synthesis(w*wave.analysis(x))
    def adj(y):
        return S(op.transpose(y))
    def evaluate(v):
        h = S(v)
        err = op.H(h)-r
        return h, .5*(energy(err)+mu*energy(v)), adj(err)+mu*v

    rhs = adj(r)
    b = norm(rhs)
    x, g, d = torch.zeros_like(rhs), rhs, rhs
    g2 = energy(g)
    stop = 'iteration_limit'
    n = 0
    while n < limit:
        if math.sqrt(g2) <= TOL*.1*b:
            stop = 'recursive_tolerance' if b else 'zero_rhs'
            break
        ld = op.H(S(d))
        ad = adj(ld)+mu*d
        p = dot(d,ad)
        expected = energy(ld)+mu*energy(d)
        require(math.isfinite(p) and p>0 and abs(p-expected)<=1e-9*expected, 'Reference SPD identity')
        a = g2/p
        x, g = x+a*d, g-a*ad
        fresh = energy(g)
        d, g2 = g+(fresh/g2)*d, fresh
        n += 1

    h, j, normal = evaluate(x)
    reproduced, j2, normal2 = evaluate(v2)
    delta = norm(reproduced-h2)/max(1., norm(h2))
    require(delta <= 2e-5, 'CG2 whitened state not reproduced in FP64')
    relative = norm(normal)/max(b,1e-30)
    ok = relative<=TOL and j<=j2+1e-10*max(1.,j2)
    result = dict(qualified=ok,iterations=n,cap=limit,tolerance=TOL,stop=stop,
                  normal_relative=relative,normal_relative_CG2=norm(normal2)/max(b,1e-30),
                  J_zero=.5*energy(r),J_CG2=j2,CG2_FP64_h_error=delta,
                  seconds=monotonic()-start)
    if not ok:
        result['reason'] = 'true relative normal residual or objective check failed'
        return None,result
    result.update(J_ref=j,J_gap=j2-j,h_CG2_norm=norm(h2),h_ref_norm=norm(h),
                  angle_deg=angle(h2,h),h_difference=norm(h2-h))
    return h,result


class Evaluation:
    def __init__(self, op, truth, payload, metrics):
        self.op, self.truth, self.metrics = op, truth, metrics
        self.y = payload['y'].double()
        self.noise = self.y-op.H(truth.double())
        self.M = self.y.numel()
        require((self.noise-.05*payload['standard_noise'].double()).abs().max()<2e-6,
                'Physical measurement mismatch')

    def __call__(self, image):
        z = image.detach().cpu().float()
        gt = self.truth
        require(z.shape == gt.shape and torch.isfinite(z).all(),'Invalid reconstruction')
        x = z.double()-gt.double()
        a, fields, proof = self.op.split(x)
        clean, noise = energy(a)/self.M, energy(self.noise)/self.M
        cross = -2*dot(a,self.noise)/self.M
        residual = energy(self.op.H(z.double())-self.y)/self.M
        require(abs(clean+noise+cross-residual) < 1e-10*max(1.,residual),'Measurement expansion')
        def to01(t):
            return ((t.clamp(-1,1)+1)/2*255).byte().float()/255
        q = self.metrics(z,gt)
        return dict(**q,**fields,proof=proof,clipped_mse=energy(z.double().clamp(-1,1)-gt.double())/z.numel(),
                    metric_mse=float((to01(z)-to01(gt)).square().mean()),
                    clean_measurement_mse=clean,observed_mse=residual,noise_mse=noise,
                    noise_cross=cross)
