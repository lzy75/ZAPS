"""Observe the signed suffix without changing RNG draws or its CG2 update."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from time import monotonic
from unittest.mock import patch

import torch

from modules import zaps_algorithm as native
from utils.a173.plan import require
from utils.a174 import solver, sampling
from .physics import reference, LIMIT, TOL

p0 = sampling.p0
TIMES = (999,518,24,0)


class Capture:
    def __init__(self):
        self.points = {}
        self.next = None

    @contextmanager
    def installed(self):
        step = native.ddpm_posterior_step
        randn = torch.randn_like

        def intercept(x,m,t,s,ab,**kw):
            if self.next is not None:
                prev = self.next
                require(t==prev['s'] and torch.equal(x,prev['cg_state']), 'B state discontinuity')
                prev['next_clean'] = m.detach().clone()
                self.next = None
            if t not in TIMES:
                return step(x,m,t,s,ab,**kw)
            require(t not in self.points and kw==dict(eta=1.,learned_log_var=None,mode='ddpm'),
                    'Unexpected innovation policy')
            draws = []
            def record(*args, **kwargs):
                z = randn(*args,**kwargs)
                draws.append(z)
                return z
            with patch.object(torch,'randn_like',record):
                raw = step(x,m,t,s,ab,**kw)
            require(len(draws)==int(s>=0), 'Unexpected DDPM innovation count')
            with torch.no_grad():
                c = solver.coefficient(ab,t,s)
                if s>=0:
                    a,b = ab[t],ab[s]
                    ratio = (1-b)/(1-a).clamp(min=1e-8)
                    mean = c*m + ((a/b).sqrt()*(1-b)/(1-a).clamp(min=1e-8))*x
                    innovation = (ratio*(1-a/b)).clamp(min=0).sqrt()*draws[0]
                    require(torch.equal(raw,mean+innovation),'DDPM innovation mismatch')
                else:
                    require(t==0 and c==1 and torch.equal(raw,m),'Terminal DDPM identity')
                    innovation = torch.zeros_like(m)
                self.active = dict(t=t,s=s,m=m.detach().clone(),uncond=raw.detach().clone(),
                                   innovation=innovation, c=c)
                self.points[t] = self.active
            return raw
        with patch.object(native,'ddpm_posterior_step',intercept):
            yield

    def wrap(self, adapter):
        update = adapter.response_update('B')
        solve = solver.solve
        def response(zaps,op,m,q,r,a,sigma,counts,*,clean_response):
            self.zaps = zaps
            i = len(adapter.grid)-1-self.index
            t = int(zaps.tau[i])
            self.index += 1
            args = (zaps,op,m,q,r,a,sigma,counts)
            if t not in TIMES:
                return update(*args,clean_response=clean_response)
            point = self.active
            require(point['t']==t and torch.equal(m,point['m']), 'Wrong clean state')
            # The published solve ends in sqrt_c(v). Capture its actual last
            # analysis input, including finite precision, rather than inverting h.
            def observe(op,wave,d,residual,alpha,sig,ledger):
                analysis = wave.analysis
                def see(x):
                    point['v'] = x.detach()
                    return analysis(x)
                with patch.object(wave,'analysis',see):
                    h,detail = solve(op,wave,d,residual,alpha,sig,ledger)
                point.update(h=h.detach(),r=residual.detach(),D=d.detach().clone(),alpha=alpha,
                             sigma=sig,root=solver.covariance(d,alpha)[1].detach(),production=detail)
                return h,detail
            with patch.object(solver,'solve',observe):
                delta,detail,module = update(*args,clean_response=clean_response)
            require(torch.equal(delta,point['c']*point['h']),'CG2 injection mismatch')
            point.update(i=i,cg_state=point['uncond']+delta.detach())
            if point['s']>=0:
                self.next = point
            return delta,detail,module
        self.index = 0
        return response

    def finish(self, output):
        require(tuple(self.points)==TIMES and self.index==30 and self.next is None and
                torch.equal(output,self.points[0]['cg_state'].cpu()), 'Lost B anchor')
        for point in self.points.values():
            for k,x in point.items():
                if torch.is_tensor(x):
                    point[k] = x.detach().cpu()


def run_suffix(model,op,y,adapter,name,prefix,cap):
    from contextlib import nullcontext
    with cap.installed() if cap else nullcontext():
        return p0.runtime.run_suffix(model,op,y,adapter.case,adapter.native_arm(name),prefix,
                    config=adapter.sampler,check=adapter.check_suffix(prefix,y),
                    response_update=cap.wrap(adapter) if cap else adapter.response_update(name))


@torch.no_grad()
def readout(zaps, s, index, states):
    dm = zaps.dm
    t = torch.full((1,),s,dtype=torch.long,device=dm.device)
    out = {}
    for name,x in states.items():
        raw = x.to(dm.device)
        eps = dm._predict_eps(raw,t)
        out[name] = zaps._tweedie_estimate(raw,eps,dm.alphas_cumprod[s],index).cpu()
    return out


def compare(outputs):
    """All deltas are within a single image, state and readout stage."""
    contrasts = (('K1','K0'),('B','K0'),('B','K1')) if 'B' in outputs else (
                 ('CG2','none'),('ref','none'),('ref','CG2'))
    deltas = {a+'-'+b:{k:v-outputs[b][k] for k,v in outputs[a].items()
                        if isinstance(v,(int,float))}
              for a,b in contrasts if a in outputs and b in outputs}
    return dict(absolute=outputs,paired=deltas)


def diagnose(cap, op, evaluate, phase):
    result = []
    wave = deepcopy(cap.zaps.dwt).cpu().double()
    for t in TIMES:
        p = cap.points[t]
        start = monotonic()
        work = Counter()
        before = op.work.copy()
        try:
            threads = torch.get_num_threads()
            try:
                # Keep the small FFTs from enlisting the full server thread pool.
                torch.set_num_threads(1)
                h,ref = reference(op,wave,p['root'],p['r'],p['sigma'],p['v'],p['h'],work)
            finally:
                torch.set_num_threads(threads)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            h,ref = None,dict(qualified=False,reason=str(exc),stop='numerical_failure',cap=LIMIT,tolerance=TOL)
        work.update(op.work-before)
        ref.update(work=work,seconds=monotonic()-start)
        corrections = {'none':torch.zeros_like(p['h']), 'CG2':p['h']}
        if h is not None:
            corrections['ref'] = h.float()
        direct = {k:p['m']+v for k,v in corrections.items()}
        states = {k:p['uncond']+p['c']*v for k,v in corrections.items()}
        require(torch.equal(states['CG2'],p['cg_state']),'Changed innovation')
        s = p['s']
        if s < 0:
            require(all(torch.equal(states[k],direct[k]) for k in states),'Different terminal stages')
            clean = states
        else:
            with phase('readout_'+str(t)) as (_,count):
                clean = readout(cap.zaps,s,p['i']-1,states)
            require(count['calls']==[s]*len(states) and count['forwards']==len(states) and
                    torch.equal(clean['CG2'],p['next_clean']), 'Next clean B mismatch')
        first = compare({k:evaluate(x) for k,x in direct.items()})
        second = first if s<0 else compare({k:evaluate(x) for k,x in clean.items()})
        result.append(dict(t=t,s=s,c=float(p['c']),alpha=float(p['alpha']),sigma=p['sigma'],
            state={k:p0.tensor_id(p[k]) for k in ('m','D','root','r','h','v','innovation','uncond')},
            latent_sha256={k:p0.tensor_id(x)['sha256'] for k,x in states.items()},
            production=p['production'],reference=ref,direct=first,after_readout=second,
            seconds=monotonic()-start))
    return result
