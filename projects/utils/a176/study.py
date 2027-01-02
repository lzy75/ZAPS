"""Replay both full A174 parents once, and branch only from their own pre-score states."""
from contextlib import contextmanager
from time import monotonic
from unittest.mock import patch

import torch

from utils.a173 import runtime
from utils.a173.plan import require, identity
from utils.a174 import reuse, sampling
from utils.a175 import evidence as prior, physics
from utils.a175.study import totals
from utils.historical_ffhq_runtime import precision
from . import rules
from .trajectory import FULL, SWAPS, CUTS, Capture, branch, paired, validate

p0 = runtime.p0


def learned(prefix):
    return {k:p0.tensor_id(prefix['entry'][k]) for k in ('initial','tau','D','zeta')}


def optimizer_id(prefix):
    o = prefix['optimizer']
    return identity(dict(groups=o['param_groups'],state={
        str(i):{k:p0.tensor_id(x) for k,x in v.items()} for i,v in o['state'].items()}))


def check_saved(source, warm, frozen):
    require(all(source.get(k)==v for k,v in frozen['source'].items()),'A175 parent record mismatch')
    require(learned(warm['prefix'])==frozen['prefix'],'A175 learned prefix mismatch')
    for name in FULL.values():
        require(name in warm['outputs'] and name in warm['grams'] and
                p0.tensor_id(warm['outputs'][name])==frozen['endpoints'][name],
                'Unavailable or mismatched original '+name)


def constraints(outputs, warm, frozen):
    checks,issues = {},[]
    for arm,name in FULL.items():
        x = outputs[arm]
        check = checks[arm] = dict(archived_bitwise=p0.tensor_id(x)==frozen['endpoints'][name],
                                   original=warm is not None)
        if warm is None:
            issues.append('Missing verified original '+name)
            continue
        ref = warm['outputs'][name]
        rel = physics.norm(x.double()-ref.double())/max(1.,physics.norm(ref.double()))
        check.update(relative=rel,bitwise=torch.equal(x,ref),within_fp32=rel<=p0.SR_PAIR_RTOL)
        if not check['within_fp32']:
            issues.append('FP32 parent mismatch '+name)
    return checks,issues


def analyze(case, model, truth, kernel, prepared, parent, frozen, ledger, folder=None,
            audit_repeat=False):
    require(not audit_repeat or torch.device(model.device).type=='cpu','Repetitions are CPU tests only')
    payload,meta,seal = prepared
    anchor = parent.fixed['cases'][case['key']]
    prior.check_case(case,anchor,meta,truth,payload,seal)
    expected = reuse.streams(case,model.device,truth.shape)
    require(expected==frozen['expected'],'A175 initial or RNG stream mismatch')
    full = sampling.Fork(case,meta)
    grid = full.grid
    require(len(grid)==30 and grid[14:16]==[334,333] and grid[-2:]==[24,0],
            'Expected 334->333 and 24->0->-1')
    source,warm = parent.select(case,full,payload,expected,meta)
    ledger.update(source=source,expected=expected,phases={},measurement=seal,
                  y=p0.tensor_id(payload['y']),standard_noise=p0.tensor_id(payload['standard_noise']))
    sync = torch.cuda.synchronize if torch.device(model.device).type == "cuda" else lambda: None
    def operator(device):
        return full.operator(case,device,size=truth.shape[-1],kernel=kernel)

    @contextmanager
    def phase(name,n,backwards):
        op = operator(model.device)
        sync()
        start = monotonic()
        with precision('LEGACY_IEEE'),p0.phase_counters(model,op) as count:
            rec = ledger['phases'][name] = dict(counts=count,backward_seconds=0.,adam_seconds=0.)
            def meter(fn,key):
                def invoke(*args,**kwargs):
                    sync()
                    begin = monotonic()
                    try:
                        return fn(*args,**kwargs)
                    finally:
                        sync()
                        rec[key] += monotonic()-begin
                return invoke
            try:
                with patch.object(torch.Tensor,'backward',meter(torch.Tensor.backward,'backward_seconds')), \
                     patch.object(torch.optim.Adam,'step',meter(torch.optim.Adam.step,'adam_seconds')):
                    yield op,count
            finally:
                sync()
                rec['seconds'] = monotonic()-start
        p0.validate_counts(count,n,backwards,grid[-n:],case['task']=='super_resolution')

    def replay(cache):
        if cache:
            y = cache['payload']['y'].to(model.device)
            prefix = cache['prefix']
            for state in prefix['optimizer']['state'].values():
                for k in ('exp_avg','exp_avg_sq'):
                    state[k] = state[k].to(model.device)
        else:
            y = payload['y'].to(model.device)
            with phase('prefix',270,9) as (op,_):
                prefix = p0.runtime.train_prefix(model,op,y,case,config=full.sampler)
        require(p0.tensor_id(y)==ledger['y'],'Changed observation')
        reuse.check_entry(prefix,full.sampler,grid,expected)
        streams = runtime.independent(prefix['entry']['initial'],payload['standard_noise'])
        require(streams['initial_sha256']==anchor['initial_stream'] and
                streams['noise_sha256']==anchor['measurement_stream'],'Wrong streams')
        ledger.update(prefix=learned(prefix),adam=optimizer_id(prefix),steps={},terminal_Ry={})
        outputs,parents,clean,first = {},{},{},{}
        full.references = [cache['grams'][k] for k in FULL.values()] if cache else []
        # Run B first for the published entry-Gram rejection before paying K0.
        for arm in ('11','00'):
            name = FULL[arm]
            cap = parents[arm] = Capture(grid,name)
            with phase(arm,30,1) as (op,count),cap.installed(model,op):
                x,detail = p0.runtime.run_suffix(model,op,y,case,full.native_arm(name),prefix,
                    config=full.sampler,check=full.check_suffix(prefix,y),
                    response_update=full.response_update(name))
            validate(full,name,detail['trace'],detail['module_counts'],count,meta)
            steps = cap.verify(detail['trace'],expected,prefix['entry']['initial'])
            require(set(cap.cuts)==set(CUTS.values()),'Lost parent cut')
            first[name] = full.first_gram(detail['trace'][0])
            outputs[arm],clean[arm],ledger['steps'][arm] = x,cap.clean,steps
            ledger['terminal_Ry'][arm] = detail['physical_rmse']**2
        ledger['gram'] = reuse.match(first['B'],first['K0'],full.dimension)
        ledger['original_gram'] = full.grams
        paired(parents['00'].steps,parents['11'].steps)
        for row in parents['11'].steps:
            if str(row['t']) in frozen['innovations']:
                require(row['innovation']==frozen['innovations'][str(row['t'])],'A175 innovation mismatch')
        ledger['forks'] = {}
        for arm,(base,n) in SWAPS.items():
            origin = parents[base]
            cut = origin.cuts[CUTS[n]]
            policy = 'B' if base=='00' else 'K0'
            with phase(arm,n,0) as (op,count):
                x,cap,ry = branch(model,op,y,full,prefix,cut,n,policy,count,meta,expected)
            paired(origin.steps,cap.steps)
            ledger['forks'][arm] = dict(parent=base,t=CUTS[n],policy=policy,
                parent_x=origin.steps[-n]['x'],paired_jumps=n,same_entry=True)
            outputs[arm],clean[arm],ledger['steps'][arm] = x,cap.clean,cap.steps
            ledger['terminal_Ry'][arm] = ry
            if audit_repeat:
                # Test fixture only. These repetitions are never in the GPU schedule.
                with phase('repeat_'+arm,n,0) as (op,count):
                    same,control,_ = branch(model,op,y,full,prefix,cut,n,FULL[base],count,meta,expected)
                paired(origin.steps,control.steps)
                require(torch.equal(same,outputs[base]),'Unswitched continuation drift')
        require(learned(prefix)==ledger['prefix'] and optimizer_id(prefix)==ledger['adam'],
                'Learned state mutated')
        if folder is not None:
            path = folder/(case['key']+'_cuts.pt')
            ledger['cuts_sha256'] = sampling.checked_tensor(path,dict(prefix=prefix,outputs=outputs,
                cuts={a:p.cuts for a,p in parents.items()}))
        return outputs,clean

    if warm:
        try:
            check_saved(source,warm,frozen)
        except prior.ERRORS as exc:
            source['reasons'].append(str(exc))
            source.update(path='cold',observation='regenerated')
            warm = None
    try:
        outputs,clean = replay(warm)
    except reuse.RejectPrefix as exc:
        if not warm:
            raise
        ledger['rejected'] = ledger['phases']
        ledger['phases'] = {}
        source.update(path='cold',observation='regenerated')
        source['reasons'].append(str(exc))
        warm = None
        full = sampling.Fork(case,meta)
        outputs,clean = replay(None)

    cost = totals(ledger['phases'])
    cold = int(warm is None)
    require(cost['forwards']==96+270*cold+36*int(audit_repeat) and
            cost['optimizer_backward_completed']==2+9*cold and
            cost['input_jvp_attempts']==cost['input_vjp_attempts']==0,'Unexpected execution cost')
    rejected = totals(ledger.get('rejected',{}))
    cost.update(rejected)
    measured = {a:p['counts']['forwards'] for a,p in ledger['phases'].items()}
    cost.update(dict(rejected_F=rejected['forwards'],cold_prefix_F=measured.get('prefix',0),
                     full_F=sum(measured[k] for k in FULL),
                     cross_F=sum(measured[k] for k,(_,n) in SWAPS.items() if n==15),
                     short_F=sum(measured[k] for k,(_,n) in SWAPS.items() if n<15),
                     repeat_F=sum(v for k,v in measured.items() if k.startswith('repeat_'))))
    require(sum(cost[k] for k in ('rejected_F','cold_prefix_F','full_F','cross_F','short_F','repeat_F'))
            ==cost['forwards'],'Unallocated denoiser work')
    ledger.update(total=cost,endpoints={a:p0.tensor_id(x) for a,x in outputs.items()})
    checks,issues = constraints(outputs,warm,frozen)
    if ledger['prefix']!=frozen['prefix']:
        issues.append('A175 learned state mismatch')
    return evaluate(case,truth,payload,operator('cpu'),outputs,clean,anchor,frozen,ledger,checks,issues)


def evaluate(case,truth,payload,op,outputs,clean,anchor,frozen,ledger,checks,issues):
    # All model calls and all retries are over. No GT enters the sampler or its choices.
    start = monotonic()
    physical = physics.Physical(op,truth.shape[-1])
    ledger['offline_cpu'] = physical.work
    score = physics.Evaluation(physical,truth,payload,p0.metrics)
    actual = {a:score(x) for a,x in outputs.items()}
    ledger['terminal_seconds'] = monotonic()-start
    for arm,name in FULL.items():
        q = actual[arm]
        previous = anchor['metrics'][name]
        delta = dict(A174={k:(q['observed_mse']**.5 if k=='physical_rmse' else q[k])-v
                           for k,v in previous.items()},
                     A175={k:q[k]-v for k,v in frozen['terminal'][name].items()})
        checks[arm]['delta'] = delta
        if any(abs(v)>rules.TOL for group in delta.values() for v in group.values()):
            issues.append('Archived quality mismatch '+name)
    start = monotonic()
    sparse = physics.Evaluation(physical,truth,payload,
        lambda z,x:dict(raw_mse=float((z.double()-x.double()).square().mean())))
    readouts = {}
    # Only stored, already paid Tweedie estimates. No extra score or GT-conditioned run.
    for arm,points in clean.items():
        readouts[arm] = {t:(score if t in (333,95,48,24,0) else sparse)(m)
                         for t,m in points.items()}
    ledger['trajectory_seconds'] = monotonic()-start
    ledger['image_metric_calls'] = len(actual)+sum('lpips' in q for d in readouts.values() for q in d.values())
    ledger['clean_readouts'] = sum(map(len,readouts.values()))
    contrasts = rules.effects({a:q['lpips'] for a,q in actual.items()},issues)
    return dict(key=case['key'],case=case,ledger=ledger,physics=physical.proof,
                terminal=actual,clean=readouts,checks=checks,issues=issues,effects=contrasts,
                propagation=rules.separation(readouts,contrasts))
