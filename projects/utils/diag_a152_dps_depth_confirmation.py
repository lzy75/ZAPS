"""Confirm DPS depth on held-out FFHQ images and collect paired reconstruction clocks."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time
from types import FunctionType

from utils import diag_a151_existing_settings_screen as screen
from utils.a54_session import exclusive

parent, panel = screen.parent, screen.panel
files, clock, native = screen.files, screen.clock, screen.native
bridge, history, shared = screen.bridge, screen.history, screen.shared
ROOT = screen.ROOT.with_name('diag_a152_dps_depth_confirmation')
TASKS = ('gaussian_deblur','motion_deblur')
IDS = tuple(f'{i:05d}' for i in range(20,30))
DEPTHS = {'K4':4, 'K8':8, 'K12':12}
ARMS = ('SCALAR',*DEPTHS)
METRICS = parent.METRICS
CLOCK_SAMPLE_SECONDS = 5.


def prepare(task, images, a102, a149, a151):
    prior = a149/f'dps_{task}'/'resolved_config.json'
    screening = a151/f'dps_{task}'/'summary.json'
    prior_plan, screened = files.read(prior), files.read(screening)
    files.require(prior_plan['experiment'] == 'A149' and prior_plan['host'] == 'dps' and prior_plan['task'] == task and
                  tuple(c['image_id'] for c in prior_plan['cases']) == parent.IDS and
                  screened['experiment'] == 'A151' and screened['host'] == 'dps' and screened['task'] == task and
                  screened['status'] == 'complete' and screened['group']['images'] == len(parent.IDS) and
                  set(('K4','K8')) <= set(screened['group']['qualified']), 'Missing matching A149/A151 DPS result')
    history_prepare = parent.prepare
    make_plan = FunctionType(history_prepare.__code__, dict(history_prepare.__globals__,IDS=IDS),
                             history_prepare.__name__)
    cfg = make_plan('dps', task, images, a102)
    held_out = {c['image_sha256'] for c in cfg['cases']}
    files.require(held_out.isdisjoint(c['image_sha256'] for c in prior_plan['cases']) and
                  cfg['checkpoint'] == prior_plan['checkpoint'] and cfg['grid'] == prior_plan['grid'] and
                  cfg['positions'] == prior_plan['positions'], 'A152 held-out or native configuration differs')
    core = panel.temporal.late.depth
    card = panel.parent.transfer.PROJECTS/'experiment_cards/A152_dps_depth_confirmation.md'
    cfg.update(experiment='A152', arms=list(ARMS), caps=DEPTHS, candidate='K4', solver_rtol=core.GRAD_RTOL,
               screen_sha256={str(p):files.digest(p) for p in (prior,screening)},
               code_sha256={str(p):files.digest(p) for p in
                            (Path(__file__),Path(parent.__file__),Path(screen.__file__),Path(core.__file__),card)})
    return cfg


def foreign_gpu_pids(device):
    try:
        result = subprocess.run(['nvidia-smi','-i',str(device),'--query-compute-apps=pid',
                                 '--format=csv,noheader,nounits'], check=True, capture_output=True,
                                text=True, timeout=3.)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [s.strip() for s in result.stdout.splitlines() if s.strip()]
    if any(not s.isdecimal() and s != 'No running processes found' for s in lines):
        return None
    return sorted(int(s) for s in lines if s.isdecimal() and int(s) != os.getpid())


@contextmanager
def gpu_samples(device):
    """Sample GPU PID metadata outside the calculation path."""
    samples = []
    stop = threading.Event()

    def sample():
        samples.append(dict(monotonic_seconds=time.monotonic(), foreign_pids=foreign_gpu_pids(device)))

    def poll():
        while not stop.wait(CLOCK_SAMPLE_SECONDS):
            sample()

    sample()
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
        sample()


def timing_status(samples):
    if any(s['foreign_pids'] for s in samples):
        return 'shared'
    if not samples or any(s['foreign_pids'] is None for s in samples):
        return 'unknown'
    return 'no_other_pid_sampled'


def measure(root, cfg, case, arm, model, wave, kernel, gpu, truth):
    import torch
    from utils.diag_pigdm_noisy_r1 import fingerprint

    grid, active = cfg['grid'], tuple(cfg['positions'])
    entry, trace = [], []
    with clock.counters(model.model) as counts:
        native.initialize_counts(counts)

        def at_entry(_network, args):
            if len(counts['calls']) == len(grid)-len(active)+1:
                entry.append(fingerprint(args[0]))

        def operation():
            started = time.perf_counter()
            y, op = parent.checked_observation(root, cfg, case, model.device, kernel, counts)
            rt = history.native({'case':case}, 'dps')
            run = rt.run
            if arm in DEPTHS:
                view = panel.parent.ObservedResponse(op)
                solve = screen.depth_function(DEPTHS[arm])

                def refine(q, residual, alpha, scalar, t, _clean):
                    data = dict(t=t,q=q,residual=residual,alpha=alpha,scalar=scalar)
                    _, delta, row = solve(wave,view,data,counts)
                    trace.append(dict(t=t,**row))
                    return delta

                run = panel.native_instrument(rt,'dps',active,(),None,refine)

            def progress(step,_counts):
                if step % 250 == 0:
                    print(f'A152 PROGRESS gpu={gpu} {case["key"]} {arm} {step}/{len(grid)} '
                          f'elapsed={time.perf_counter()-started:.1f}s',flush=True)
            return run(model,op,y,case,'SHRINK',cfg['diffusion_config'],cfg['dps_root'],counts,progress=progress)

        with model.model.register_forward_pre_hook(at_entry), gpu_samples(gpu) as samples:
            (output, detail), seconds = clock.clocks(torch.cuda.synchronize,operation)
        rng = history.fingerprint(detail,shared.rng(),counts,'dps')
    panel.count_budget(counts,len(grid),0,len(grid),grid)
    files.require(len(entry)==1 and detail['grid']==grid and
                  [p['t'] for p in detail['trace'] if 'weight' in p]==grid and
                  tuple(p['t'] for p in trace)==(active if arm in DEPTHS else ()) and
                  all(p['updates']<=DEPTHS.get(arm,0) for p in trace), 'A152 replay or depth coverage differs')
    files.require(bool(torch.isfinite(output).all()), 'Nonfinite output')
    metrics = bridge.output_metrics(output,truth)
    status = timing_status(samples)
    row = dict(**metrics,full_seconds=seconds,timing_status=status,gpu=gpu,gpu_samples=samples,
               method_nfe=len(grid),input_vjp=len(grid),late_entry=entry[0],pairing=rng,counts=counts,
               physical_updates=sum(p['updates'] for p in trace),
               budget_stops=sum(p['stop']=='iteration_budget' for p in trace))
    files.write(root/f'{arm}_trace.json',trace)
    print('A152 COMPLETE',case['key'],arm,metrics['quality'],
          f'{seconds:.2f}s', status, 'updates=',row['physical_updates'],flush=True)
    return row


def run_case(folder, cfg, case, model, wave, kernel, gpu, index):
    from modules.main_single import load_image_as_tensor

    truth = load_image_as_tensor(case['image'])
    sha = parent.observation(folder,'dps',case,truth,model.device,kernel)
    arms = {}
    # Rotate so every arm runs early and late, then reverse alternate blocks.
    order = ARMS if (index//len(ARMS))%2 == 0 else ARMS[::-1]
    offset = index%len(ARMS)
    for arm in (*order[offset:],*order[:offset]):
        arms[arm] = measure(folder,cfg,case,arm,model,wave,kernel,gpu,truth)
        first = next(iter(arms.values()))
        files.require(arms[arm]['pairing']==first['pairing'] and arms[arm]['late_entry']==first['late_entry'],
                      'A152 candidate and scalar do not share initial/final RNG and first active state')
    actual = {k:sum(r['counts'].get(k,0) for r in arms.values()) for k in panel.COSTS}
    artifacts = {'observation.pt':sha,**{f'{arm}_trace.json':files.digest(folder/f'{arm}_trace.json') for arm in ARMS}}
    return dict(status='complete',case=case,arms=arms,actual_cost=actual,artifacts=artifacts)


def summarize(cases):
    stats = {}
    clean = [r for r in cases if all(a['timing_status']=='no_other_pid_sampled' for a in r['arms'].values())]
    for name in ARMS:
        rows = [r['arms'][name] for r in cases]
        stats[name] = dict(quality={m:statistics.mean(v['quality'][m] for v in rows) for m in METRICS},
                           seconds_mean=statistics.mean(v['full_seconds'] for v in rows),
                           seconds_median=statistics.median(v['full_seconds'] for v in rows),
                           nfe=rows[0]['method_nfe'],input_vjp=rows[0]['input_vjp'],
                           mean_physical_updates=statistics.mean(r['physical_updates'] for r in rows),
                           mean_refinement_H=statistics.mean(r['counts'].get('refinement_H',0) for r in rows),
                           mean_refinement_Ht=statistics.mean(r['counts'].get('refinement_Ht',0) for r in rows),
                           gpu_sessions=dict(Counter(r['timing_status'] for r in rows)))
    pairs = []
    for c,ref in [*((n,'SCALAR') for n in DEPTHS),('K4','K12'),('K8','K12')]:
        row = screen.paired(cases,c,ref)
        ratios = [r['arms'][c]['full_seconds']/r['arms'][ref]['full_seconds'] for r in cases]
        row['time_ratio_median'] = statistics.median(ratios)
        row['no_other_pid_pairs'] = len(clean)
        row['no_other_pid_time_ratio_median'] = (
            statistics.median(r['arms'][c]['full_seconds']/r['arms'][ref]['full_seconds'] for r in clean)
            if clean else None)
        pairs.append(row)
    return dict(images=len(cases),arms=stats,paired=pairs)


def execute(task, root, gpu, images, a102, a149, a151):
    import numpy as np
    import torch
    from modules.main_single import load_diffusion_model
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    cfg = prepare(task,images,a102,a149,a151)
    root.mkdir(parents=True,exist_ok=True)
    with exclusive(root/'worker.lock'):
        path, plan = root/'summary.json', root/'resolved_config.json'
        if plan.is_file():
            files.require(files.read(plan)==cfg,'A152 frozen plan changed')
        else:
            files.write(plan,cfg)
        if path.is_file() and files.read(path)['status']=='complete':
            print('A152 SUMMARY',task,files.read(path)['group'],flush=True)
            return
        report = dict(experiment='A152',task=task,status='running',cases=[],gpu=gpu,
                      actual_cost=dict.fromkeys(panel.COSTS,0),cost_is_lower_bound=False)
        files.write(path,report)
        try:
            report['resource'] = panel.admission.check(torch,root)
            model = load_diffusion_model('ffhq','cuda:0')
            model.model.load_state_dict(torch.load(cfg['checkpoint']['path'],map_location='cpu',
                                                   weights_only=True),strict=True)
            model.model.eval()
            wave = OrthogonalDWT2D(wave='db4',level=3).to(model.device)
            kernel = None if cfg['kernel'] is None else np.load(cfg['kernel'],allow_pickle=False)
            with precision('LEGACY_IEEE'),frozen_network(model.model),input_vjp_parameters(model.model),native.dps_reference_scope():
                for index, case in enumerate(cfg['cases']):
                    folder = root/'cases'/case['key']
                    state = folder/'run.json'
                    if state.is_file():
                        row = files.read(state)
                        files.require(row['status']=='complete' and row['case']==case and
                                      all(files.digest(folder/name)==sha for name,sha in row['artifacts'].items()),
                                      f'Incomplete or changed A152 case at {folder}')
                    else:
                        folder.mkdir(parents=True)
                        files.write(state,dict(status='running',case=case))
                        row = run_case(folder,cfg,case,model,wave,kernel,gpu,index)
                        files.write(state,row)
                    report['cases'].append(row)
                    for name,count in row['actual_cost'].items():
                        report['actual_cost'][name] += count
                    files.write(path,report)
            expected = len(cfg['cases'])*len(ARMS)*len(cfg['grid'])
            files.require(report['actual_cost']['forwards']==expected==report['actual_cost']['input_vjp_attempts'],
                          'A152 total calls differ')
            report.update(status='complete',group=summarize(report['cases']))
        except BaseException as error:
            report.update(status='failed',error=repr(error),cost_is_lower_bound=True)
            raise
        finally:
            files.write(path,report)
    print('A152 SUMMARY',task,report['group'],flush=True)


def matrix(root):
    root.mkdir(parents=True,exist_ok=True)
    summary = []
    with (root/'timing.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('task','image','method','seconds','gpu','gpu_sample_status','physical_updates',
                         'refinement_H','refinement_Ht','nfe','input_vjp',*METRICS))
        for task in TASKS:
            path=root/task/'summary.json'
            report=files.read(path) if path.is_file() else dict(status='missing')
            records=report.get('cases',[])
            row=dict(task=task,status=report['status'],completed_cases=len(records))
            if row['status']=='complete':
                row.update(report['group'],actual_cost=report['actual_cost'])
            if report.get('error'):
                row['error']=report['error']
            summary.append(row)
            for case in records:
                for name,arm in case['arms'].items():
                    writer.writerow((task,case['case']['image_id'],name,arm['full_seconds'],arm['gpu'],arm['timing_status'],
                                     arm['physical_updates'],arm['counts'].get('refinement_H',0),
                                     arm['counts'].get('refinement_Ht',0),arm['method_nfe'],arm['input_vjp'],
                                     *(arm['quality'][m] for m in METRICS)))
            print('A152 MATRIX',row,flush=True)
    files.write(root/'matrix.json',summary)
    done=sum(r['status']=='complete' for r in summary)
    print('A152 REPORT',root/'matrix.json',f'{done}/{len(TASKS)}',root/'timing.csv',flush=True)
    return done==len(TASKS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=(*TASKS,'matrix'))
    parser.add_argument('--gpu',type=int)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--images',type=Path,default=Path('/home/lzy/FFHQ/00000/00000'))
    parser.add_argument('--a102',type=Path,default=Path(parent.zaps.rules.ROOT))
    parser.add_argument('--a149',type=Path,default=parent.ROOT)
    parser.add_argument('--a151',type=Path,default=screen.ROOT)
    args=parser.parse_args()
    root=args.root.resolve()
    sources=tuple(p.resolve() for p in (args.a102,args.a149,args.a151))
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in sources):
        parser.error('A152 output must be separate from parent results')
    if args.mode=='matrix':
        raise SystemExit(0 if matrix(root) else 1)
    if args.gpu is None:
        parser.error('--gpu must match the allocated physical GPU index')
    execute(args.mode,root/args.mode,args.gpu,args.images.resolve(),*sources)


if __name__=='__main__':
    main()
