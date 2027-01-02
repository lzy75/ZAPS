"""Observe the actual DDPM call and branch *before* denoising the cut state."""
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

import torch

from modules import zaps_algorithm as native
from utils.a173.plan import require
from utils.a174 import sampling, solver

p0 = sampling.p0
CUTS = {15:333, 2:24, 1:0}
FULL = {'00':'K0','11':'B'}
# Names encode the original background, not the order in which arms finish.
SWAPS = {'01':('00',15),'10':('11',15),
         '01_2':('00',2),'10_2':('11',2),'01_1':('00',1),'10_1':('11',1)}
ARMS = (*FULL,*SWAPS)


def sha(x):
    return p0.tensor_id(x)['sha256']


def rng():
    return dict(cpu=torch.get_rng_state().clone(),cuda=torch.cuda.get_rng_state_all())


def restore(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def stamp(state):
    return dict(cpu=sha(state['cpu']),cuda=list(map(sha,state['cuda'])))


class Capture:
    def __init__(self, grid, policy):
        self.grid = grid
        self.policy = policy
        self.steps, self.clean, self.cuts = [], {}, {}

    @contextmanager
    def installed(self, model, op):
        predict, jump, transpose = model._predict_eps, native.ddpm_posterior_step, op.transpose

        def observe(x, time):
            t = int(time.item())
            j = len(self.steps)
            require(j<len(self.grid) and self.grid[j]==t, 'Unexpected model call')
            state = rng()
            if t in CUTS.values():
                self.cuts[t] = dict(x=x.detach().cpu().clone(),rng=state)
            self.steps.append(dict(step=30-len(self.grid)+j,t=t,parameter_index=len(self.grid)-1-j,policy=self.policy,
                                   x=sha(x),before=stamp(state)))
            return predict(x,time)

        def ddpm(x,m,t,s,ab,**kw):
            point = self.steps[-1]
            require(t==point['t'] and sha(x)==point['x'] and point['before']==stamp(rng())
                    and kw==dict(eta=1.,learned_log_var=None,mode='ddpm'),'DDPM entry changed')
            draws = []
            randn = torch.randn_like
            def record(*args,**kwargs):
                z = randn(*args,**kwargs)
                draws.append(z)
                return z
            with patch.object(torch,'randn_like',record):
                raw = jump(x,m,t,s,ab,**kw)
            require(len(draws)==int(s>=0),'Innovation count mismatch')
            with torch.no_grad():
                c = solver.coefficient(ab,t,s)
                if s>=0:
                    a,b = ab[t],ab[s]
                    variance = (1-b)/(1-a).clamp(min=1e-8)*(1-a/b)
                    innovation = variance.clamp(min=0).sqrt()*draws[0]
                    mean = c*m+((a/b).sqrt()*(1-b)/(1-a).clamp(min=1e-8))*x
                    require(torch.equal(raw,mean+innovation),'Unexpected DDPM innovation')
                else:
                    require(t==0 and c==1 and torch.equal(raw,m),'Incorrect terminal jump')
                    innovation = torch.zeros_like(m)
                self.clean[t] = m.detach().cpu().clone()
                point.update(next_t=s,m=sha(m),unconditional=sha(raw),draw=sha(draws[0]) if draws else None,
                             innovation=sha(innovation),after=stamp(rng()))
            return raw

        def adjoint(r,*a,**kw):
            # The native direction takes the first transpose of y-A m.
            if self.steps and 'r' not in self.steps[-1]:
                self.steps[-1]['r'] = sha(r)
            return transpose(r,*a,**kw)
        with patch.object(model,'_predict_eps',observe),patch.object(native,'ddpm_posterior_step',ddpm), \
             patch.object(op,'transpose',adjoint):
            yield

    def verify(self, trace, expected, start):
        require(len(trace)==len(self.steps)==len(self.grid) and self.steps[0]['x']==sha(start),
                'Incomplete or shifted rollout')
        for j,(row,pt) in enumerate(zip(trace,self.steps)):
            require((row['step'],row['t'],row['next_t'])==(j,pt['t'],pt['next_t']) and 'r' in pt,
                    'Wrong step, next time or residual')
            if j:
                require(pt['before']==self.steps[j-1]['after'],'RNG discontinuity')
            pt['slot'] = row
        last = dict(cpu=expected['final_cpu_rng']['sha256'],
                    cuda=[v['sha256'] for v in expected['final_cuda_rng']])
        require(stamp(rng())==last==self.steps[-1]['after'],'RNG exit differs from A174')
        return self.steps


def paired(full, part):
    """Compare innovation and both RNG states everywhere. Only the first input is shared."""
    require(0<len(part)<=len(full),'Invalid fork length')
    for j,(a,b) in enumerate(zip(full[-len(part):],part)):
        keys = ['step','parameter_index','t','next_t','draw','innovation','before','after']
        if j==0:
            keys.extend(['x','m','r','unconditional'])
        for k in keys:
            require(a[k]==b[k],f'Fork mismatch at {a["t"]} in {k}')


def branch(model, op, y, full, prefix, cut, n, policy, count, meta, expected):
    """Resume the published loop with original ascending parameter indices n-1 ... 0."""
    z = native.ZAPS(model,op,**full.sampler)
    entry = prefix['entry']
    with torch.no_grad():
        z.zeta.copy_(entry['zeta'])
        z.D.copy_(entry['D'])
    opt = torch.optim.Adam([z.zeta,z.D],lr=z.lr)
    opt.load_state_dict(deepcopy(prefix['optimizer']))
    opt.zero_grad()
    restore(dict(cpu=entry['cpu_rng'],cuda=entry['cuda_rng']))
    full.check_suffix(prefix,y)(z,y,entry['initial'].to(model.device),opt)
    require(not z.surrogate_score_jacobian and len(z.tau)==30,'Unexpected score path')
    adapter = sampling.Fork(full.case,meta)
    adapter.grid = full.grid[-n:]
    # B computes one diagnostic Gram at this local entry. Do not use the
    # t=999 reference there. Keep this H action in the branch ledger.
    adapter.references = []
    z.tau = z.tau[:n]
    require(int(z.tau[-1])==CUTS[n] and z.tau.tolist()==adapter.grid[::-1],'Wrong suffix indices')
    x = cut['x'].clone().to(model.device)
    cap = Capture(adapter.grid,policy)
    restore(cut['rng'])
    with cap.installed(model,op):
        out,trace,module = p0.runtime._custom_suffix(
            z,y,x,adapter.native_arm(policy),response_update=adapter.response_update(policy))
    # Retain the native terminal observation for the action and residual audit.
    # The optimizer update after this output cannot affect the returned tensor.
    with torch.no_grad():
        ry = float((op.H(out)-y).double().square().mean())
    require(torch.isfinite(out).all() and ry>=0,'Invalid fork terminal')
    validate(adapter,policy,trace,module,count,meta)
    cap.verify(trace,expected,x)
    return out.detach().cpu(),cap,ry


def validate(adapter,policy,trace,module,count,meta):
    if policy=='B':
        sampling.verify_b(trace,adapter.grid,adapter.dimension,count,module)
    else:
        n = len(adapter.grid)
        adapter.verify_suffix('K0',trace,count,meta)
        require(count['base_H_actions']==3*n+1 and count['base_adjoint_actions']==n and
                count['dwt_analysis']==count['dwt_synthesis']==n,'Wrong K0 action counts')
