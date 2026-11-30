"""Transfer the physical-depth sweep to the remaining ten FFHQ cells."""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import statistics
from unittest.mock import patch

from utils import diag_a151_existing_settings_screen as screen
from utils import diag_a152_dps_depth_confirmation as confirmed
from utils import equal_nfe_feedback_runtime as base_diagonal
from utils.a54_session import exclusive

temporal, parent, panel = screen.temporal, screen.parent, screen.panel
files, clock, native, zaps = screen.files, screen.clock, screen.native, screen.zaps
bridge = screen.bridge
ROOT = screen.ROOT.with_name('diag_a153_depth_transfer')
DEPTHS = (1, 2, 4, 8, 12)
METRICS = parent.METRICS
CELLS = tuple((host,task) for host,task in parent.CELLS if not (host=='dps' and task in confirmed.TASKS))
USE_TEMPORAL = ('super_resolution','inpainting')


def screen_controls(root, host, task, originals, hashes):
    if (host,task) not in (('dps','super_resolution'),('pigdm','inpainting')):
        return {}
    source=root/f'{host}_{task}'
    summary=source/'summary.json'
    report=files.read(summary)
    files.require(report['experiment']=='A151' and report['status']=='complete' and
                  report['host']==host and report['task']==task and len(report['cases'])==len(originals),
                  'Need complete A151 depth controls')
    hashes[str(summary)]=files.digest(summary)
    results={}
    for _,original,_,previous in originals:
        key=original['case']['key']
        folder=source/'cases'/key
        path=folder/'run.json'
        row=files.read(path)
        files.require(row==next(r for r in report['cases'] if r['case']['key']==key) and
                      row['status']=='complete' and row['case']==original['case'] and
                      row['arms']['TEMPORAL']==previous['arms']['TEMPORAL'],
                      'A151 depth control does not match A150')
        hashes[str(path)]=files.digest(path)
        max_updates=None
        if host=='pigdm':
            trace=folder/'K4_trace.json'
            sha=files.digest(trace)
            files.require(sha==row['artifacts']['K4_trace.json'],'A151 physical trace changed')
            hashes[str(trace)]=sha
            steps=files.read(trace)['physical']
            files.require(tuple(s['t'] for s in steps)==panel.schedule(host)[1] and
                          sum(s['updates'] for s in steps)==row['arms']['K4']['physical_updates'],
                          'A151 physical trace is incomplete')
            max_updates=max(s['updates'] for s in steps)
        results[key]=({name:row['arms'][name] for name in ('K4','K8')},max_updates)
    return results


def zaps_extended(original,z,op,clean,q,residual,alpha,sigma,module,k,trace):
    """Continue the actual A102 step in its own coordinates and adjoint."""
    import torch

    first, detail, module=original(z,op,clean,q,residual,alpha,sigma,module)
    accepted=detail['status']=='CLOSED_DIAGONAL_ACCEPTED'
    if k==1 or not accepted:
        trace.append(dict(updates=int(accepted),stop=detail['status']))
        return first,detail,module
    with torch.no_grad():
        scale=alpha.sqrt().clamp(min=1e-8)
        base=op.H(clean)
        adjoint=op.base.transpose if hasattr(op,'base') else op.transpose
        target=detail['scalar']['weight']*base_diagonal._informative(residual,op).double()
        support=z.dwt.analysis(q)!=0
        module['module_dwt_analysis']+=1

        def error(delta):
            return base_diagonal._informative(op.H(clean+delta/scale)-base,op).double()-target

        def gradient(err):
            embedded=base_diagonal._observed_tensor(err,base,op)
            module['module_adjoint_actions']+=1
            module['module_dwt_analysis']+=1
            return z.dwt.analysis(adjoint(embedded.to(base.dtype))/scale)*support

        start=z.dwt.synthesis(z.dwt.analysis(q)*support*detail['scalar']['gamma'])
        module['module_dwt_analysis']+=1
        module['module_dwt_synthesis']+=1
        g0=base_diagonal._norm(gradient(error(start)))
        delta=first.detach()
        err=error(delta)
        loss=.5*base_diagonal._dot(err,err)
        updates,stop=1,'iteration_budget'
        while updates<k:
            g=gradient(err)
            energy=base_diagonal._dot(g,g)
            if g0<=1e-24 or math.sqrt(max(0.,energy))/g0<=panel.temporal.late.depth.GRAD_RTOL:
                stop='projected_gradient_tolerance'
                break
            direction=z.dwt.synthesis(g)
            module['module_dwt_synthesis']+=1
            response=base_diagonal._informative(op.H(clean+direction/scale)-base,op)
            curvature=base_diagonal._dot(response,response)
            files.require(math.isfinite(curvature) and curvature>0,'A153 unresolved ZAPS curvature')
            candidate=delta-(energy/curvature)*direction
            after=error(candidate)
            value=.5*base_diagonal._dot(after,after)
            tolerance=128*torch.finfo(clean.dtype).eps*max(1.,loss)
            files.require(math.isfinite(value) and value<=loss+tolerance,'A153 ZAPS proxy increased')
            delta,err,loss=candidate,after,value
            updates+=1
    trace.append(dict(updates=updates,stop=stop,proxy_final=loss))
    return delta+(first-first.detach()),detail,module


def zaps_runs(cfg,case,source,model,wave,kernel,schedule,order,gpu):
    import torch

    grid,active,warm=schedule
    device=model.device
    use_temporal=case['task'] in USE_TEMPORAL
    original=zaps.repaired.exact_diagonal_with_native_straight_through
    with clock.counters(model.model) as prefix_count, confirmed.gpu_samples(gpu) as prefix_samples:
        def train():
            y,op=parent.checked_observation(source,cfg,case,device,kernel,prefix_count)
            return zaps.train_prefix(model,op,y,case)
        prefix,prefix_seconds=clock.clocks(torch.cuda.synchronize,train)
    panel.count_budget(prefix_count,270,9,0,grid*9)
    phases={'prefix':prefix_count}
    results={}
    ref_rng=None
    for k in (1,*order):
        trace,physical=[],[]
        with clock.counters(model.model) as counts:
            native.initialize_counts(counts)
            counts.update(graph_builds=0,graph_actions=0)

            def extended(*args):
                return zaps_extended(original,*args,k,physical)

            def sample():
                y,op=parent.checked_observation(source,cfg,case,device,kernel,counts)
                context=nullcontext()
                if use_temporal:
                    geom=panel.method.Geometry(case['task'],op,torch.zeros((1,3,256,256),device=device),counts)
                    hook=temporal.zaps_hook(geom,wave,case['sigma'],active,warm,counts,trace)
                    context=patch.object(zaps,'_custom_suffix',hook)
                with context,patch.object(zaps.repaired,'exact_diagonal_with_native_straight_through',extended):
                    return zaps.run_suffix(model,op,y,case,parent.ZAPS_SUFFIXES['DIAGONAL'],prefix)

            with confirmed.gpu_samples(gpu) as samples:
                (out,detail),seconds=clock.clocks(torch.cuda.synchronize,sample)
        panel.count_budget(counts,30,1,0,grid)
        files.require(len(physical)==len(grid) and [p['t'] for p in detail['trace']]==grid and
                      tuple(p['t'] for p in trace)==(active if use_temporal else ()) and
                      all(p['updates']<=k for p in physical),'A153 ZAPS coverage differs')
        if ref_rng is None:
            ref_rng=detail['final_rng']
        else:
            files.require(parent.rng_equal(ref_rng,detail['final_rng']),'A153 ZAPS RNG differs')
        for name,value in detail['module_counts'].items():
            if name in counts:
                counts[name]+=value
        phases[f'K{k}']=counts
        results[k]=(out,prefix_seconds+seconds,physical,trace,
                    confirmed.timing_status(prefix_samples+samples))
    return results,phases


def quality(output,truth,seconds,physical,trace,timing_status,reference):
    import torch
    files.require(bool(torch.isfinite(output).all()),'Nonfinite A153 reconstruction')
    return dict(**bridge.output_metrics(output,truth),full_seconds=seconds,timing_source='A153',
                timing_status=timing_status,
                method_nfe=reference['method_nfe'],input_vjp=reference['input_vjp'],
                optimizer_backward=reference['optimizer_backward'],
                physical_updates=sum(p['updates'] for p in physical),
                mean_beta=statistics.mean(p['beta'] for p in trace) if trace else None)


def run_case(folder,cfg,original_folder,original,previous,known,model,wave,kernel,schedule,gpu,index):
    from modules.main_single import load_image_as_tensor

    case,host=original['case'],cfg['host']
    use_temporal=case['task'] in USE_TEMPORAL
    archived=previous['arms']['TEMPORAL'] if use_temporal else original['arms']['DIAGONAL']
    ref=original['arms']['DIAGONAL']
    truth=(screen.shared.load_image if host=='pigdm' else load_image_as_tensor)(case['image'])
    archived=dict(archived,timing_source='A150' if use_temporal else 'A149')
    stored,active_max=known
    arms={'SCALAR':dict(original['arms']['SCALAR'],timing_source='A149'),
          **{n:dict(r,timing_source='A151') for n,r in stored.items()}}
    arms['K1' if host=='zaps' else 'K12']=archived
    if host=='pigdm' and active_max is not None:
        for k in (1,2):
            if active_max<=k:
                # The K4 trajectory never reaches the shorter cap on this image.
                arms[f'K{k}']=dict(arms['K4'],equivalent_to='K4')
    missing=[k for k in DEPTHS if f'K{k}' not in arms]
    if index%2:
        missing.reverse()
    phases={}
    if host=='zaps':
        runs,phases=zaps_runs(cfg,case,original_folder,model,wave,kernel,schedule,missing,gpu)
    else:
        runs={}
        for k in missing:
            print('A153 START',host,case['key'],f'K{k}',flush=True)
            with confirmed.gpu_samples(gpu) as samples:
                out,seconds,counts,physical,trace=screen.native_sample(cfg,case,original_folder,model,wave,
                                                                      kernel,k,use_temporal,schedule,ref)
            phases[f'K{k}']=counts
            runs[k]=(out,seconds,physical,trace,confirmed.timing_status(samples))
    artifacts={}
    for k,(out,seconds,physical,trace,timing_status) in runs.items():
        row=quality(out,truth,seconds,physical,trace,timing_status,ref)
        if host=='zaps' and k==1:
            drift={m:abs(row['quality'][m]-archived['quality'][m]) for m in METRICS}
            files.require(drift['psnr']<=.002 and drift['ssim']<=.0002 and drift['lpips']<=.0002 and
                          abs(row['raw_mse']-archived['raw_mse'])<=2e-6,
                          f'A153 ZAPS K1 replay differs: {drift}')
        arms[f'K{k}']=row
        path=folder/f'K{k}_trace.json'
        files.write(path,dict(physical=physical,temporal=trace))
        artifacts[path.name]=files.digest(path)
        print('A153 COMPLETE',host,case['key'],f'K{k}',row['quality'],f'{seconds:.2f}s',timing_status,
              'updates=',row['physical_updates'],flush=True)
    cost={key:sum(c.get(key,0) for c in phases.values()) for key in panel.COSTS}
    expected=(270+30*len(runs)) if host=='zaps' else len(cfg['grid'])*len(runs)
    files.require(cost['forwards']==expected,'A153 total case NFE differs')
    return dict(status='complete',case=case,arms=arms,actual_cost=cost,artifacts=artifacts)


def summarize(cases,host):
    reference='K1' if host=='zaps' else 'K12'
    depth_names=[f'K{k}' for k in DEPTHS]
    arms={}
    for name in ('SCALAR',*depth_names):
        rows=[case['arms'][name] for case in cases]
        updates=[r['physical_updates'] for r in rows if 'physical_updates' in r]
        arms[name]=dict(quality={m:statistics.mean(r['quality'][m] for r in rows) for m in METRICS},
                        mean_seconds=statistics.mean(r['full_seconds'] for r in rows),
                        mean_physical_updates=statistics.mean(updates) if len(updates)==len(rows) else None,
                        timing_sources=sorted({r['timing_source'] for r in rows}),
                        shared_timing_cases=sum(r.get('timing_status')=='shared' for r in rows),
                        equivalent_cases=sum('equivalent_to' in r for r in rows),
                        nfe=rows[0]['method_nfe'],input_vjp=rows[0]['input_vjp'])
    pairs=[screen.paired(cases,n,'SCALAR') for n in depth_names]
    passing=[r['candidate'] for r in pairs if r['passes']]
    return dict(images=len(cases),arms=arms,paired=pairs+[screen.paired(cases,n,reference)
                for n in depth_names if n!=reference], reference=reference,
                lowest_passing_depth=passing[0] if passing else None,
                highest_psnr_passing_depth=max(passing,key=lambda n:arms[n]['quality']['psnr']) if passing else None)


def execute(host,task,root,gpu,a149,a150,a151):
    import numpy as np
    import torch
    from modules.main_single import load_diffusion_model
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    cfg,originals,hashes,grid,active,warm=screen.inputs(host,task,a149,a150)
    known=screen_controls(a151,host,task,originals,hashes)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root/'worker.lock'):
        path,plan=root/'summary.json',root/'resolved_config.json'
        config=dict(experiment='A153',host=host,task=task,depths=list(DEPTHS),input_sha256=hashes,
                    code_sha256=files.digest(__file__),use_temporal=task in USE_TEMPORAL)
        if plan.is_file():
            files.require(files.read(plan)==config,'A153 frozen config changed')
        else:
            files.write(plan,config)
        if path.is_file() and files.read(path)['status']=='complete':
            print('A153 SUMMARY',host,task,files.read(path)['group'],flush=True)
            return
        report=dict(experiment='A153',host=host,task=task,status='running',cases=[],
                    actual_cost=dict.fromkeys(panel.COSTS,0),cost_is_lower_bound=False)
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
                for i,(source,original,_,previous) in enumerate(originals):
                    key=original['case']['key']
                    folder=root/'cases'/key
                    state=folder/'run.json'
                    if state.is_file():
                        row=files.read(state)
                        files.require(row['status']=='complete' and row['case']==original['case'] and
                                      all(files.digest(folder/n)==h for n,h in row['artifacts'].items()),
                                      f'Incomplete or changed A153 case: {folder}')
                    else:
                        folder.mkdir(parents=True)
                        files.write(state,dict(status='running',case=original['case']))
                        row=run_case(folder,cfg,source,original,previous,known.get(key,({},None)),model,
                                     wave,kernel,(grid,active,warm),gpu,i)
                        files.write(state,row)
                    report['cases'].append(row)
                    for name,cost in row['actual_cost'].items():
                        report['actual_cost'][name]+=cost
                    files.write(path,report)
            report.update(status='complete',group=summarize(report['cases'],host))
        except BaseException as e:
            report.update(status='failed',error=repr(e),cost_is_lower_bound=True)
            raise
        finally:
            files.write(path,report)
    print('A153 SUMMARY',host,task,report['group'],flush=True)


def matrix(root,a152):
    rows=[]
    for host,task in parent.CELLS:
        independent=host=='dps' and task in confirmed.TASKS
        path=(a152/task if independent else root/f'{host}_{task}')/'summary.json'
        report=files.read(path) if path.is_file() else dict(status='missing')
        row=dict(host=host,task=task,status=report['status'],source=str(path),
                 panel='A152 independent' if independent else 'A153 development')
        if report['status']=='complete':
            if independent:
                files.require(report['experiment']=='A152','Wrong independent report')
                row['confirmed_K4']=next(p['passes'] for p in report['group']['paired']
                                         if (p['candidate'],p['reference'])==('K4','SCALAR'))
            row.update(report['group'])
        if report.get('error'):
            row['error']=report['error']
        rows.append(row)
        print('A153 MATRIX',row,flush=True)
    files.write(root/'matrix.json',rows)
    done=sum(r['status']=='complete' for r in rows)
    print('A153 REPORT',root/'matrix.json',f'{done}/12',flush=True)
    return done==len(parent.CELLS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host',choices=(*panel.HOSTS,'matrix'))
    parser.add_argument('task',choices=panel.TASKS,nargs='?')
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--gpu',type=int)
    args=parser.parse_args()
    root=args.root.resolve()
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in (parent.ROOT,temporal.ROOT,screen.ROOT,confirmed.ROOT)):
        parser.error('A153 and parent roots must be disjoint')
    if args.host=='matrix':
        raise SystemExit(0 if matrix(root,confirmed.ROOT) else 1)
    if (args.host,args.task) not in CELLS or args.gpu is None:
        parser.error('register a transfer cell and GPU')
    execute(args.host,args.task,root/f'{args.host}_{args.task}',args.gpu,parent.ROOT,temporal.ROOT,screen.ROOT)


if __name__=='__main__':
    main()
