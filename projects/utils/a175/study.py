"""Single-case replay and the two paired diagnostic stages, never an optimizer policy."""
from collections import Counter
from contextlib import contextmanager
from time import monotonic

import torch

from utils.a173 import accounting, runtime
from utils.a173.plan import require
from utils.a174 import sampling, reuse
from utils.historical_ffhq_runtime import precision
from . import evidence, probes, physics

p0 = runtime.p0


def totals(phases):
    result = Counter()
    for name,v in phases.items():
        c = v['counts']
        accounting.add_counts(result,c)
        kind = 'readout_F' if name.startswith('readout_') else 'replay_F'
        result[kind] += c['forwards']
    return result


def analyze(c, model, truth, kernel, prepared, parent, ledger):
    payload,meta,seal = prepared
    anchor = parent.fixed['cases'][c['key']]
    evidence.check_case(c,anchor,meta,truth,payload,seal)
    sr = c['task']=='super_resolution'
    size = truth.shape[-1]
    expected = reuse.streams(c,model.device,truth.shape)
    adapter = sampling.Fork(c,meta)
    source,warm = parent.select(c,adapter,payload,expected,meta)
    ledger.update(source=source,phases={},expected=expected)
    if warm:
        payload = warm['payload']
    y = payload['y'].to(model.device)
    sync = torch.cuda.synchronize if y.is_cuda else lambda: None

    def operator(device):
        return adapter.operator(c,device,size=size,kernel=kernel)

    @contextmanager
    def phase(name):
        op = operator(model.device)
        sync()
        start = monotonic()
        with precision('LEGACY_IEEE'),p0.phase_counters(model,op) as count:
            record = ledger['phases'][name] = dict(counts=count)
            try:
                yield op,count
            finally:
                sync()
                record['seconds'] = monotonic()-start
        if not name.startswith('readout_'):
            n = 9 if name=='prefix' else 1
            p0.validate_counts(count,30*n,n,adapter.grid,sr)

    def replay(warm):
        if warm:
            prefix = warm['prefix']
            for state in prefix['optimizer']['state'].values():
                for key in ('exp_avg','exp_avg_sq'):
                    state[key] = state[key].to(model.device)
        else:
            with phase('prefix') as (op,_):
                prefix = p0.runtime.train_prefix(model,op,y,c,config=adapter.sampler)
        reuse.check_entry(prefix,adapter.sampler,adapter.grid,expected)
        entry = prefix['entry']
        streams = runtime.independent(entry['initial'],payload['standard_noise'])
        require(streams['initial_sha256']==anchor['initial_stream'] and
                streams['noise_sha256']==anchor['measurement_stream'],'Sampler or noise stream drift')
        ledger['prefix'] = {k:p0.tensor_id(entry[k]) for k in ('initial','zeta','D','tau')}
        adapter.references = list(warm['grams'].values()) if warm else []
        outputs = dict(warm['outputs']) if warm else {}
        first = dict(warm['grams']) if warm else {}
        cap = probes.Capture()
        ledger.update(exit_rng={},replayed=[])
        for name in c['arms']:
            if name!='B' and name in outputs:
                continue
            ledger['replayed'].append(name)
            with phase(name) as (op,count):
                x,detail = probes.run_suffix(model,op,y,adapter,name,prefix,cap if name=='B' else None)
            trace = detail['trace']
            if name=='B':
                sampling.verify_b(trace,adapter.grid,adapter.dimension,count,detail['module_counts'])
                cap.finish(x)
            else:
                adapter.verify_suffix(name,trace,count,meta)
            first[name] = adapter.first_gram(trace[0])
            rng = detail['final_rng']
            exit_state = ledger['exit_rng'][name] = dict(cpu=p0.tensor_id(rng['cpu']),
                                                          cuda=list(map(p0.tensor_id,rng['cuda'])))
            require(exit_state==dict(cpu=expected['final_cpu_rng'],cuda=expected['final_cuda_rng']),
                    'Replay RNG mismatch: '+name)
            if name=='B':
                # A174 stores no intermediate images. Its terminal remains the
                # terminal arm, even when the replay is only FP32-equivalent.
                ledger['B_replay'] = dict(id=p0.tensor_id(x),original='B' in outputs)
                if 'B' in outputs:
                    delta = physics.norm(x.double()-outputs[name].double())/max(1.,physics.norm(x.double()))
                    ledger['B_replay'].update(relative=delta,bitwise=torch.equal(x,outputs[name]),
                                              within_fp32=delta<=p0.SR_PAIR_RTOL)
            outputs.setdefault(name,x)
        ledger['gram'] = {k:reuse.match(first['B'],first[k],adapter.dimension) for k in ('K0','K1')}
        ledger['parent_gram'] = adapter.grams
        return outputs,cap

    try:
        outputs,cap = replay(warm)
    except reuse.RejectPrefix as exc:
        if not warm:
            raise
        ledger['rejected'] = ledger['phases']
        ledger['phases'] = {}
        source.update(path='cold',observation='regenerated')
        source['reasons'].append(repr(exc))
        payload = prepared[0]
        y = payload['y'].to(model.device)
        adapter = sampling.Fork(c,meta)
        outputs,cap = replay(None)

    start = monotonic()
    op = physics.Physical(operator('cpu'),size)
    ledger['offline_cpu'] = op.work
    evaluator = physics.Evaluation(op,truth,payload,p0.metrics)
    terminal = probes.compare({name:evaluator(x) for name,x in outputs.items()})
    ledger['terminal_seconds'] = monotonic()-start
    ledger['endpoints'] = {name:p0.tensor_id(x) for name,x in outputs.items()}
    # Archive concordance is reported only AFTER reconstruction and never
    # selects a trajectory or retries a case using GT.
    residuals = {}
    for name,q in terminal['absolute'].items():
        target = anchor['metrics'][name]
        residuals[name] = {k:(q['observed_mse']**.5 if k=='physical_rmse' else q[k])-v
                           for k,v in target.items()}
    ledger['archived_metric_delta'] = residuals
    points = probes.diagnose(cap,op,evaluator,phase)
    cost = totals(ledger['phases'])
    expected_f = 30*len(ledger['replayed'])+270*int(source['path']=='cold')
    extra = sum(2+int(p['reference']['qualified']) for p in points if p['s']>=0)
    require(cost['replay_F']==expected_f and cost['readout_F']==extra and
            cost['optimizer_backward_completed']==expected_f//30 and
            cost['input_jvp_attempts']==cost['input_vjp_attempts']==0,'Unexpected diagnostic work')
    rejected = totals(ledger.get('rejected',{}))
    cost.update(rejected)
    cost['rejected_F'] = rejected['forwards']
    ledger['total'] = cost
    return dict(key=c['key'],case=c,physics=op.proof,terminal=terminal,probes=points,ledger=ledger)
