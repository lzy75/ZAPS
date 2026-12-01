"""Frozen depth holdout and read-only trajectory probes of the SR mechanisms."""
import argparse
from collections import Counter
from pathlib import Path
import random
import statistics
from types import FunctionType
from unittest.mock import patch

from utils import diag_a153_depth_transfer as transfer
from utils.a54_session import exclusive

screen, confirmed, parent, panel = transfer.screen, transfer.confirmed, transfer.parent, transfer.panel
temporal, zaps = transfer.temporal, transfer.zaps
files, clock, native, bridge = transfer.files, transfer.clock, transfer.native, transfer.bridge
history, shared, audit = screen.history, screen.shared, temporal.audit
ROOT = transfer.ROOT.with_name('diag_a154_depth_holdout_sr_audit')
IDS = confirmed.IDS
HOLDOUT = {
    ('zaps','gaussian_deblur'): (1,4,12),
    ('zaps','motion_deblur'): (1,4,12),
    ('zaps','inpainting'): (1,),
    ('dps','inpainting'): (1,),
    ('pigdm','gaussian_deblur'): (8,12),
    ('pigdm','motion_deblur'): (2,12),
}
DIAGNOSTICS = (('pigdm','super_resolution'),('dps','super_resolution'))
DIAGNOSTIC_IDS = ('00010','00014','00018')
DPS_PROBES = (99,74,49,24,0)
METRICS = parent.METRICS
REPLAY_LIMIT = dict(psnr=.002,ssim=.0002,lpips=.0002,raw_mse=2e-6)
PROJECTION_CELL = 'sr_audit_pigdm_super_resolution'
PROJECTION_RETRY = PROJECTION_CELL+'_r1'
PROJECTION_ERROR = 'AttributeError("module \'utils.diag_a151_existing_settings_screen\' has no attribute \'audit\'")'


def holdout_inputs(host,task,images,a102,a149,a153):
    folder=f'{host}_{task}'
    old_path=a149/folder/'resolved_config.json'
    selected_path=a153/folder/'summary.json'
    old,selected=files.read(old_path),files.read(selected_path)
    caps=HOLDOUT[host,task]
    files.require(old['experiment']=='A149' and old['host']==host and old['task']==task and
                  tuple(c['image_id'] for c in old['cases'])==parent.IDS and
                  selected['experiment']=='A153' and selected['status']=='complete' and
                  selected['host']==host and selected['task']==task and
                  selected['group']['images']==len(parent.IDS) and
                  selected['group']['lowest_passing_depth']==f'K{caps[0]}',
                  'A154 frozen selection does not match A153')
    prepare=FunctionType(parent.prepare.__code__,dict(parent.prepare.__globals__,IDS=IDS),parent.prepare.__name__)
    cfg=prepare(host,task,images,a102)
    hashes={c['image_sha256'] for c in old['cases']}
    files.require(all(c['image_sha256'] not in hashes for c in cfg['cases']) and
                  all(cfg[k]==old[k] for k in ('checkpoint','grid','positions','kernel')),
                  'A154 disjoint holdout or native configuration differs')
    cfg.update(experiment='A154',depths=list(caps),
               arms=['SCALAR',*(f'K{k}' for k in caps)],
               screening_sha256={str(p):files.digest(p) for p in (old_path,selected_path)})
    return cfg


def scalar(cfg,case,folder,model,kernel,gpu,tap=None):
    import torch
    from utils.diag_pigdm_noisy_r1 import fingerprint

    host, device=cfg['host'],model.device
    grid,active,_=panel.schedule(host)
    entry=[]
    with clock.counters(model.model) as counts:
        native.initialize_counts(counts)

        def at_entry(_network,args):
            if len(counts['calls'])==len(grid)-len(active)+1:
                entry.append(fingerprint(args[0]))

        def operation():
            y,op=parent.checked_observation(folder,cfg,case,device,kernel,counts)
            rt=history.native({'case':case},host)
            run=rt.run if tap is None else dps_probe(rt.run,[],tap)
            if host=='pigdm':
                return run('A154',model,op,y,case,'SHRINK',counts)
            return run(model,op,y,case,'SHRINK',cfg['diffusion_config'],cfg['dps_root'],counts)

        with model.model.register_forward_pre_hook(at_entry),confirmed.gpu_samples(gpu) as samples:
            (out,detail),seconds=clock.clocks(torch.cuda.synchronize,operation)
        pair=history.fingerprint(detail,shared.rng(),counts,host)
    panel.count_budget(counts,len(grid),0,len(grid),grid)
    files.require(len(entry)==1 and detail['grid']==grid and [p['t'] for p in detail['trace'] if 'weight' in p]==grid,
                  'A154 scalar grid or entry differs')
    return out,seconds,counts,dict(pairing=pair,late_entry=entry[0]),confirmed.timing_status(samples)


def zaps_holdout_runner():
    original="return zaps.run_suffix(model,op,y,case,parent.ZAPS_SUFFIXES['DIAGONAL'],prefix)"
    # Insert the scalar into the same shared-prefix session; depth arms use the
    # exact A153 continuation and geometry without copying its solver.
    return audit.insert_probe(transfer.zaps_runs,[
        ('for k in (1,*order):','for k in order:'),
        ('                if use_temporal:','                if use_temporal and k != 0:'),
        (original,
         "return zaps.run_suffix(model,op,y,case,parent.ZAPS_SUFFIXES['SCALAR' if k==0 else 'DIAGONAL'],prefix)"),
        ('len(physical)==len(grid)','len(physical)==(len(grid) if k else 0)'),
        ('(active if use_temporal else ())','(active if use_temporal and k else ())'),
        ("phases[f'K{k}']=counts","phases['SCALAR' if k==0 else f'K{k}']=counts"),
    ])


def scored(out,truth,seconds,status,host,trace):
    import torch
    files.require(bool(torch.isfinite(out).all()),'Nonfinite A154 output')
    n=len(panel.schedule(host)[0])
    return dict(**bridge.output_metrics(out,truth),full_seconds=seconds,timing_status=status,
                method_nfe=300 if host=='zaps' else n,input_vjp=0 if host=='zaps' else n,
                physical_updates=sum(p['updates'] for p in trace))


def holdout_case(folder,cfg,case,model,wave,kernel,gpu,index):
    from modules.main_single import load_image_as_tensor

    host,task=cfg['host'],cfg['task']
    truth=(shared.load_image if host=='pigdm' else load_image_as_tensor)(case['image'])
    observation_sha=parent.observation(folder,host,case,truth,model.device,kernel)
    grid,active,warm=panel.schedule(host)
    order=(0,*cfg['depths'])
    shift=index%len(order)
    order=(*order[shift:],*order[:shift])
    phases,arms={},{}
    if host=='zaps':
        results,phases=zaps_holdout_runner()(cfg,case,folder,model,wave,kernel,(grid,active,warm),order,gpu)
    else:
        # Replay the scalar first to obtain the fingerprint for all candidates.
        out,sec,count,ref,status=scalar(cfg,case,folder,model,kernel,gpu)
        results={0:(out,sec,[],[],status)}
        phases['SCALAR']=count
        for k in (k for k in order if k):
            with confirmed.gpu_samples(gpu) as samples:
                out,sec,count,physical,trace=screen.native_sample(
                    cfg,case,folder,model,wave,kernel,k,task=='inpainting',(grid,active,warm),ref)
            phases[f'K{k}']=count
            results[k]=(out,sec,physical,trace,confirmed.timing_status(samples))
    artifacts={'observation.pt':observation_sha}
    for k,(out,seconds,physical,trace,status) in results.items():
        name=f'K{k}' if k else 'SCALAR'
        arms[name]=scored(out,truth,seconds,status,host,physical)
        path=folder/f'{name}_trace.json'
        files.write(path,dict(physical=physical,temporal=trace))
        artifacts[path.name]=files.digest(path)
        print('A154 COMPLETE',host,case['key'],name,arms[name]['quality'],f'{seconds:.2f}s',status,flush=True)
    cost={k:sum(p.get(k,0) for p in phases.values()) for k in panel.COSTS}
    expected=(270+30*len(arms)) if host=='zaps' else len(grid)*len(arms)
    files.require(cost['forwards']==expected,'A154 actual holdout NFE differs')
    return dict(case=case,arms=arms,cost=cost,artifacts=artifacts,status='complete')


def compare_replay(output,truth,ref):
    result=bridge.output_metrics(output,truth)
    drift={k:abs(result['quality'][k]-ref['quality'][k]) for k in METRICS}
    drift['raw_mse']=abs(result['raw_mse']-ref['raw_mse'])
    files.require(all(drift[k]<=v for k,v in REPLAY_LIMIT.items()),f'A154 SR replay differs: {drift}')
    return drift


def pigdm_projection_probe(record):
    original=temporal.rules.controller

    def observe(geom,t,before,projected,supported,support):
        row=dict(t=t, active_support_fraction=float(support.float().mean()))
        for key,image in (('before',before),('null_projected',projected),('support_restored',supported)):
            magnitude=audit.norm(image)
            response=audit.norm(geom.view.H(image))
            row[key]=dict(image_norm=magnitude,observation_norm=response,
                          relative_response=response/max(magnitude,1e-30))
        record.append(row)

    before='        proposal = geom.weak(proposal)'
    after='        physical_response = geom.view.H(physical/scale)'
    return audit.insert_probe(original,[
        (before,'        unprojected = proposal\n'+before+'\n        null_projected = proposal'),
        (after,'        observe_projection(geom,t,unprojected,null_projected,proposal,support)\n'+after)
    ],observe_projection=observe)


def dps_probe(function,edits,tap,**bindings):
    line='                    clean=x_0_hat.detach();q=-rules.SCALE*grad.detach()'
    return audit.insert_probe(function,[*edits,(line,line+'\n                    clean_tap(t,clean)')],
                              clean_tap=tap,**bindings)


def diagnostic_case(folder,cfg,source,original,old,model,wave,kernel,gpu):
    from modules.main_single import load_image_as_tensor

    host,case=cfg['host'],original['case']
    truth=(shared.load_image if host=='pigdm' else load_image_as_tensor)(case['image'])
    reference=original['arms']['DIAGONAL']
    grid,active,warm=panel.schedule(host)
    if host=='pigdm':
        stages=[]
        with patch.object(temporal.rules,'controller',pigdm_projection_probe(stages)):
            out,seconds,count,_,trace=screen.native_sample(cfg,case,source,model,wave,kernel,12,True,
                                                           (grid,active,warm),reference)
        files.require(tuple(p['t'] for p in stages)==active,'A154 projection stage coverage differs')
        for p,t in zip(stages,trace):
            p['beta']=t['beta']
        result=dict(stages=stages,diagnostic_H=3*len(stages),seconds=seconds,
                    replay=compare_replay(out,truth,old['arms']['TEMPORAL']))
        costs=[count]
    else:
        clean={'SCALAR':{},'TEMPORAL':{}}

        def tap(destination):
            def remember(t,prediction):
                if t in DPS_PROBES:
                    destination[t]=prediction.detach().cpu()
            return remember

        out0,sec0,count0,identity,_=scalar(cfg,case,source,model,kernel,gpu,tap(clean['SCALAR']))
        files.require(identity['pairing']==reference['pairing'] and identity['late_entry']==reference['late_entry'],
                      'A154 DPS scalar is unpaired')
        insert=audit.insert_probe

        def with_probe(function,edits,**bindings):
            line='                    clean=x_0_hat.detach();q=-rules.SCALE*grad.detach()'
            return insert(function,[*edits,(line,line+'\n                    clean_tap(t,clean)')],
                          clean_tap=tap(clean['TEMPORAL']),**bindings)

        with patch.object(audit,'insert_probe',with_probe):
            out1,sec1,count1,_,_=screen.native_sample(cfg,case,source,model,wave,kernel,12,True,
                                                     (grid,active,warm),reference)
        files.require(all(tuple(c)==DPS_PROBES for c in clean.values()),'A154 DPS stage probes differ')
        clean['SCALAR']['output']=out0
        clean['TEMPORAL']['output']=out1
        metrics={arm:{str(t):bridge.output_metrics(v,truth)['quality'] for t,v in stages.items()}
                 for arm,stages in clean.items()}
        result=dict(stages=metrics,seconds=dict(SCALAR=sec0,TEMPORAL=sec1),
                    replay=dict(SCALAR=compare_replay(out0,truth,original['arms']['SCALAR']),
                                TEMPORAL=compare_replay(out1,truth,old['arms']['TEMPORAL'])))
        costs=[count0,count1]
    cost={k:sum(c.get(k,0) for c in costs) for k in panel.COSTS}
    return dict(status='complete',case=case,cost=cost,artifacts={},**result)


def summarize(records,host,task,mode):
    if mode=='holdout':
        names=tuple(records[0]['arms'])
        arms={}
        for name in names:
            group=[r['arms'][name] for r in records]
            arms[name]=dict(quality={m:statistics.mean(v['quality'][m] for v in group) for m in METRICS},
                            seconds=statistics.mean(v['full_seconds'] for v in group),
                            physical_updates=statistics.mean(v['physical_updates'] for v in group),
                            timing_status=dict(Counter(v['timing_status'] for v in group)),
                            nfe=group[0]['method_nfe'],input_vjp=group[0]['input_vjp'])
        paired=[]
        for name in (name for name in names if name!='SCALAR'):
            row=screen.paired(records,name,'SCALAR')
            row['worst_psnr_delta']=min(r['arms'][name]['quality']['psnr']-r['arms']['SCALAR']['quality']['psnr']
                                        for r in records)
            row['median_paired_time_ratio']=statistics.median(r['arms'][name]['full_seconds']/r['arms']['SCALAR']['full_seconds']
                                                              for r in records)
            rng=random.Random(154000)
            count=len(records)
            draws=[rng.choices(range(count),k=count) for _ in range(2000)]
            row['paired_bootstrap_95']={}
            for metric in METRICS:
                deltas=[r['arms'][name]['quality'][metric]-r['arms']['SCALAR']['quality'][metric] for r in records]
                means=sorted(statistics.mean(deltas[i] for i in draw) for draw in draws)
                row['paired_bootstrap_95'][metric]=[means[49],means[1949]]
            paired.append(row)
        return dict(images=len(records),armed_candidate=f'K{HOLDOUT[host,task][0]}',arms=arms,paired=paired)
    if host=='pigdm':
        points=[p for row in records for p in row['stages']]
        means={key:statistics.mean(p[key]['relative_response'] for p in points)
               for key in ('before','null_projected','support_restored')}
        return dict(images=len(records),positions=len(points),mean_relative_response=means,
                    response_reappears=sum(p['null_projected']['relative_response']<=2e-6 and
                                           p['support_restored']['relative_response']>2e-6 for p in points),
                    mean_beta=statistics.mean(p['beta'] for p in points),
                    diagnostic_H=sum(r['diagnostic_H'] for r in records))
    metrics={}
    for stage in (*map(str,DPS_PROBES),'output'):
        metrics[stage]={metric:statistics.mean(r['stages']['TEMPORAL'][stage][metric]-
                                               r['stages']['SCALAR'][stage][metric] for r in records)
                        for metric in METRICS}
    return dict(images=len(records),mean_temporal_minus_scalar=metrics,interpretation='matched absolute timestep; stage association')


def execute(host,task,mode,root,gpu,images):
    import numpy as np
    import torch
    from contextlib import nullcontext
    from modules.main_single import load_diffusion_model
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    if mode=='holdout':
        cfg=holdout_inputs(host,task,images,Path(zaps.rules.ROOT),parent.ROOT,transfer.ROOT)
        rows=[(c,None,None,None) for c in cfg['cases']]
        sources=cfg['source_sha256']
    else:
        cfg,originals,sources,_,_,_=screen.inputs(host,task,parent.ROOT,temporal.ROOT)
        rows=[(original['case'],source,original,old) for source,original,_,old in originals
              if original['case']['image_id'] in DIAGNOSTIC_IDS]
        files.require(tuple(c['image_id'] for c,*_ in rows)==DIAGNOSTIC_IDS,'A154 diagnostic identities differ')
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root/'worker.lock'):
        path,plan=root/'summary.json',root/'resolved_config.json'
        card=panel.parent.transfer.PROJECTS/'experiment_cards/A154_depth_holdout_sr_audit.md'
        config=dict(experiment='A154',mode=mode,host=host,task=task,settings=cfg,input_sha256=sources,
                    code_sha256={str(p):files.digest(p) for p in
                                 (Path(__file__),Path(transfer.__file__),Path(temporal.__file__),card)})
        if plan.is_file():
            files.require(files.read(plan)==config,'A154 frozen settings differ')
        else:
            files.write(plan,config)
        if path.is_file() and files.read(path)['status']=='complete':
            print('A154 SUMMARY',mode,host,task,files.read(path)['group'],flush=True)
            return
        report=dict(experiment='A154',status='running',mode=mode,host=host,task=task,cases=[],
                    cost=dict.fromkeys(panel.COSTS,0),cost_is_lower_bound=False)
        files.write(path,report)
        try:
            report['resource']=panel.admission.check(torch,root)
            model=load_diffusion_model('ffhq','cuda:0')
            model.model.load_state_dict(torch.load(cfg['checkpoint']['path'],map_location='cpu',
                                                   weights_only=True),strict=True)
            model.model.eval()
            wave=OrthogonalDWT2D(wave='db4',level=3).to(model.device)
            kernel=None if cfg['kernel'] is None else np.load(cfg['kernel'],allow_pickle=False)
            scope=native.dps_reference_scope() if host=='dps' else nullcontext()
            derivative=input_vjp_parameters(model.model) if host!='zaps' else nullcontext()
            with precision('LEGACY_IEEE'),frozen_network(model.model),derivative,scope:
                for i,(case,source,original,old) in enumerate(rows):
                    folder=root/'cases'/case['key']
                    state=folder/'run.json'
                    if state.is_file():
                        row=files.read(state)
                        files.require(row['status']=='complete' and row['case']==case and
                                      all(files.digest(folder/n)==h for n,h in row['artifacts'].items()),
                                      f'Incomplete or changed A154 case: {folder}')
                    else:
                        folder.mkdir(parents=True)
                        files.write(state,dict(status='running',case=case))
                        print('A154 CASE',mode,host,case['key'],flush=True)
                        row=(holdout_case(folder,cfg,case,model,wave,kernel,gpu,i) if mode=='holdout' else
                             diagnostic_case(folder,cfg,source,original,old,model,wave,kernel,gpu))
                        files.write(state,row)
                    report['cases'].append(row)
                    for name,n in row['cost'].items():
                        report['cost'][name]+=n
                    files.write(path,report)
            if mode=='holdout':
                per_case=270+30*len(cfg['arms']) if host=='zaps' else len(cfg['grid'])*len(cfg['arms'])
            else:
                per_case=len(cfg['grid'])*(2 if host=='dps' else 1)
            files.require(report['cost']['forwards']==per_case*len(rows),'A154 actual total NFE differs')
            report.update(status='complete',group=summarize(report['cases'],host,task,mode))
        except BaseException as error:
            report.update(status='failed',error=repr(error),cost_is_lower_bound=True)
            raise
        finally:
            files.write(path,report)
    print('A154 SUMMARY',mode,host,task,report['group'],flush=True)


def matrix(root):
    matrix=[]
    for mode,cells in (('holdout',HOLDOUT),('sr_audit',DIAGNOSTICS)):
        for host,task in cells:
            name=f'{mode}_{host}_{task}'
            path=root/name/'summary.json'
            retry=root/PROJECTION_RETRY/'summary.json'
            if name==PROJECTION_CELL and retry.is_file():
                path=retry
            report=files.read(path) if path.is_file() else dict(status='missing')
            row=dict(mode=mode,host=host,task=task,status=report['status'],
                     completed_cases=len(report.get('cases',[])),source=str(path))
            if report['status']=='complete':
                row.update(report['group'],cost=report['cost'])
            if report.get('error'):
                row['error']=report['error']
            matrix.append(row)
            print('A154 MATRIX',row,flush=True)
    files.write(root/'matrix.json',matrix)
    counts={mode:sum(r['mode']==mode and r['status']=='complete' for r in matrix) for mode in ('holdout','sr_audit')}
    print('A154 REPORT',root/'matrix.json',counts,flush=True)
    return counts==dict(holdout=len(HOLDOUT),sr_audit=len(DIAGNOSTICS))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('holdout','sr_audit','matrix'))
    parser.add_argument('host',choices=panel.HOSTS,nargs='?')
    parser.add_argument('task',choices=panel.TASKS,nargs='?')
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--images',type=Path,default=Path('/home/lzy/FFHQ/00000/00000'))
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--retry-projection',action='store_true',
                        help='Run only the known failed PiGDM projection audit in a new cell directory')
    args=parser.parse_args()
    root=args.root.resolve()
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in (parent.ROOT,temporal.ROOT,transfer.ROOT,screen.ROOT)):
        parser.error('A154 output must be separate from parent results')
    if args.mode=='matrix':
        raise SystemExit(0 if matrix(root) else 1)
    if (args.host,args.task) not in (HOLDOUT if args.mode=='holdout' else DIAGNOSTICS) or args.gpu is None:
        parser.error('register a cell and GPU')
    cell=f'{args.mode}_{args.host}_{args.task}'
    if args.retry_projection:
        files.require(cell==PROJECTION_CELL,'Only the PiGDM projection audit has this retry mode')
        previous=files.read(root/cell/'summary.json')
        files.require(previous['status']=='failed' and previous.get('cases')==[] and
                      previous.get('error')==PROJECTION_ERROR,'Previous failure does not match the projection bug')
        cell=PROJECTION_RETRY
    execute(args.host,args.task,args.mode,root/cell,args.gpu,args.images.resolve())


if __name__=='__main__':
    main()
