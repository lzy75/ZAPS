"""Signed A175 diagnostic. No sampler or transport at import time."""
import argparse
from collections import Counter
from unittest.mock import patch
from pathlib import Path
import re
from time import monotonic

import torch

from utils.a173 import approval, runtime
from utils.a173.plan import REPO, digest, require
from utils.a174 import device, guard
from utils.historical_ffhq_runtime import precision
from . import evidence as ev, study, output


def prepare(engine, cases, config):
    """Meter CPU observations separately. No neural-network hooks here."""
    original, grad = runtime.p0.operator, torch.autograd.grad
    work = {}
    current = None

    def observed(c, *args, **kwargs):
        nonlocal current
        op = original(c,*args,**kwargs)
        require(c['key'] not in work,'Duplicate operator in admission')
        current = count = work[c['key']] = Counter()
        def observe(method,key):
            def call(*a,**kw):
                count[key] += 1
                return method(*a,**kw)
            return call
        op.H = observe(op.H,'H')
        op.transpose = observe(op.transpose,'Ht')
        if hasattr(op,'down_sample'):
            def backend(*_):
                count['resizer_backend'] += 1
            op.down_sample.register_forward_pre_hook(backend)
        return op

    def physical(*a,**kw):
        current['physical_vjp'] += 1
        return grad(*a,**kw)

    with patch.object(runtime.p0,'operator',observed),patch.object(torch.autograd,'grad',physical):
        config['measurements'] = engine.prepare(cases,config,None,{})
    for c in cases:
        key = c['key']
        require(work[key]['physical_vjp']==engine.prepared[key][1]['gate']['explicit_physical_vjp']
                and work[key]['H']==4 and work[key]['Ht']==2,'Changed observation gate')
    config['observation_actions'] = work


def execute(args, review):
    from modules.diffusion_model import ImageNetDiffusionModel, _precompute_diffusion_params
    from utils.a67_model_freeze import frozen_network
    start = monotonic()
    root = args.root
    fixed = ev.archive()
    cases = ev.cases()
    binding = device.bind(args.gpu)
    engine = runtime.Production(root,args.pin,args.gpu)
    config = engine.qualify(cases)
    require(binding['uuid']==engine.uuid,'GPU identity drift during admission')
    config.update(experiment='A175',card_sha256=digest(ev.CARD),review=review,
                  alpha_clock=runtime.p0.tensor_id(_precompute_diffusion_params()['alphas_cumprod']),
                  device_binding=binding,archive=ev.RESULT,parent=ev.PIN)
    ev.qualify(config,fixed['common'])
    prepare(engine,cases,config)
    config['qualification_seconds'] = monotonic()-start
    guard.save(root/'resolved_config.json',config)
    guard.store(root/'card.md',ev.CARD.read_bytes())
    parent = ev.Parent(ev.PARENT,fixed)
    start_load = monotonic()
    ck = engine.checkpoints['imagenet']
    require(digest(ck['path'])==ck['sha256'], 'Changed model file')
    model = ImageNetDiffusionModel(ck['path'],device='cuda:0')
    require(runtime.p0.tensor_id(model.alphas_cumprod)==config['alpha_clock'] and
            all(p.dtype==torch.float32 for p in model.model.parameters()),'Wrong clock or precision')
    torch.cuda.synchronize()
    load_seconds = monotonic()-start_load
    guard.save(root/'model.json',dict(seconds=load_seconds))
    rows = []
    for case in cases:
        key = case['key']
        started = monotonic()
        ledger = {}
        print('A175',key,flush=True)
        guard.save(root/'status.json',dict(status='running',case=key,completed=len(rows)))
        try:
            require(device.framework_uuid()==engine.uuid,'GPU identity drift')
            path = engine.paths['imagenet_'+case['image_id']]
            require(digest(path)==case['image_sha256'],'Input changed')
            truth = runtime.rt.load_truth('zaps',path)
            if not rows:
                gate = runtime.p0.metric_gate(truth)
                require(gate['backbone']['sha256']==runtime.BACKBONE and
                        gate['calibration']['sha256']==runtime.CALIBRATION,'Metric assets changed')
                guard.save(root/'metric_smoke.json',gate)
            kernel = engine.kernel if case['task']=='motion_deblur' else None
            with frozen_network(model.model),precision('LEGACY_IEEE'):
                row = study.analyze(case,model,truth,kernel,engine.prepared[key],parent,ledger)
            row.update(wall_seconds=monotonic()-started)
            sha = guard.save(root/(key+'.json'),row)
            require(digest(root/(key+'.json'))==sha,'Case write mismatch')
            rows.append(row)
        except BaseException:
            guard.save(root/'partial.json',dict(case=key,lower_bound=ledger,seconds=monotonic()-started))
            raise
    return output.summarize(rows,args.pin,monotonic()-start,dict(
        load_seconds=load_seconds,qualification_seconds=config['qualification_seconds'],
        observations=config['observation_actions'],device=config['device'],binding=binding,
        measurements=config['measurements']))


def dispatch(args):
    root = args.root
    guard.directory(root)
    require(re.fullmatch(r'[a-zA-Z0-9_-]{8,60}-probes',root.name) and
            root.name==root.parent.name+'-probes' and root.parent/'checkout'==REPO and
            not any(root.iterdir()) and re.fullmatch('[0-9a-f]{40}',args.pin), 'Unsafe launch')
    review = approval.verify(REPO,ev.CARD,ev.CARD.read_text(),args.pin)
    require(approval.git(REPO,'merge-base',ev.PIN,args.pin).decode().strip()==ev.PIN,
            'Missing A174 ancestor')
    try:
        files = execute(args,review)
        output.finish(root,files)
    except BaseException as exc:
        guard.save(root/'failure.json',dict(status='failed',error=repr(exc)))
        print('A175 failed. Preserved partial records:',root,flush=True)
        raise
    return 0


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--gpu',required=True)
    parser.add_argument('--root',required=True,type=Path)
    raise SystemExit(dispatch(parser.parse_args()))
