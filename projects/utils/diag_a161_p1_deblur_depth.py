"""A161 P1: independent deblur depth runner with immutable parent observations."""
import argparse
from contextlib import nullcontext
import csv
import itertools
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

PROJECTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECTS), str(PROJECTS.parent)]

from utils import a161_p1_protocol as protocol
from utils import paper_clock_alignment as io
from utils.a54_session import exclusive
from utils.historical_ffhq_runtime import precision

p = protocol.a154
METRICS = (*p.METRICS,'raw_mse')
COSTS = (*p.panel.COSTS, 'optimizer_backward_completed','score_vjp_completed','physical_vjp',
         'base_H_actions','base_adjoint_actions','base_regularized_solves','base_fft_actions','base_ifft_actions',
         'module_H_actions','module_fft_actions','module_ifft_actions','corrections')
DEFAULT_RESULTS = Path('/data0/lzy/ZAPS-results')


def code_identity():
    def git(*args):
        return subprocess.check_output(['git','-C',str(PROJECTS.parent),*args],text=True).strip()
    commit = git('rev-parse','HEAD')
    io.require(git('merge-base',commit,protocol.BASE)==protocol.BASE and
               not git('status','--porcelain','--untracked-files=no'), 'P1 requires its clean isolated checkout')
    return dict(commit=commit, tree=git('rev-parse','HEAD^{tree}'), base=protocol.BASE)


def preflight(args, root, gate, state):
    from PIL import Image
    from modules.diffusion_model import FFHQDiffusionModel

    a160, cells = protocol.archive_cells(args.preset)
    host, arms = protocol.PRESETS[args.preset]
    gate['archived_sources'] = dict(commit=protocol.ARCHIVE, a160=a160,
                                    evidence=protocol.asset(protocol.EVIDENCE), card_v2_sha256=protocol.CARD_SHA)
    gate['binding'] = {}
    checkpoint = protocol.asset(args.checkpoint or cells[0]['protocol']['checkpoint']['path'],
                                io.CHECKPOINTS['ffhq']['sha256'])
    library = protocol.verify_model_library()
    first = protocol.asset(args.images/'00020.png',cells[0]['cases'][0]['image_sha256'])
    metric = protocol.metric_gate(protocol.truth(host,first['path']))
    resolved = dict(experiment='A161', phase='p1', preset=args.preset, code=code_identity(),
                    archived_sources=gate['archived_sources'], checkpoint=checkpoint, model_library=library,
                    model_config=FFHQDiffusionModel.MODEL_CONFIG, metrics=metric, timestamp=time.time(),
                    method=dict(target='original noise-aware omega on all native steps', temporal=False,
                        optimizer_backward=0, score_jvp=0, solver_rtol=.01,
                        line_search='A135 / A151 cap on original A118 projected depth',
                        clock_scope='loaded same-batch observation, native operator/sampler to synchronized CPU output'),
                    replay_limits=protocol.REPLAY_LIMIT, budget=protocol.expected_budget(host, arms), cells=[])
    for entry in cells:
        frozen = entry['protocol']
        task = frozen['task']
        cell = dict(host=host, task=task, grid=frozen['grid'], positions=frozen['positions'], arms=list(arms),
                    archive_plan=entry['archive_plan'], archive_summary=entry['archive_summary'],
                    replay_arms=entry['replay_arms'], parent_code_sha256=entry['code_sha256'],
                    source_release=protocol.A154_EXECUTION if host=='pigdm' else protocol.A152_SOURCE,
                    source_folder=str(args.parent_results/entry['parent_folder']), cases=[])
        cell_id = f'{host}_{task}'
        cell_gate = gate['binding'][cell_id] = dict(adapter=protocol.adapter_gate(host,frozen),
            parent_quality_transfer='unqualified', case_gates={},
            reason=('A154 persisted no late_entry or per-arm pairing; A160 fixed archive has no completed pairs'
                    if host=='pigdm' else
                    'A152 fingerprints present; archived output lacks an exact execution commit for historical transfer'))
        if host=='dps':
            cell.update(diffusion_config=frozen['diffusion_config'], dps_root=str(PROJECTS.parent/'DPS'))
        cell['kernel'] = (None if frozen['kernel'] is None else
                          protocol.asset(frozen['kernel'],frozen['source_sha256'][frozen['kernel']]))
        kernel = protocol.kernel_array(cell['kernel'])
        for original in entry['cases']:
            state.update(cell=cell_id, case=original['key'], operation='bind_parent_observation')
            image = protocol.asset(args.images/f'{original["image_id"]}.png',original['image_sha256'])
            with Image.open(image['path']) as png:
                io.require(png.format=='PNG' and png.size==(256,256),f'Wrong PNG format: {image["path"]}')
                png.verify()
            obs_path = Path(cell['source_folder'])/'cases'/original['key']/'observation.pt'
            payload = protocol.observation(obs_path,original['observation_sha256'])
            cpu_gate = protocol.adjoint_and_observation(cell,dict(original,image=image['path']),kernel,'cpu',payload)
            saved = root/'observations'/cell_id/(original['image_id']+'.pt')
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(obs_path,saved)
            copy = protocol.asset(saved,original['observation_sha256'])
            cell['cases'].append(dict(original,image=image['path'],observation=copy,
                                      read_only_parent_observation=str(obs_path)))
            cell_gate['case_gates'][original['key']] = dict(cpu_gate, image=image, observation=copy)
            io.write(root/'gate.json',gate)
        resolved['cells'].append(cell)
    state.update(cell=None,case=None,operation='cpu_preflight_complete')
    io.write(root/'resolved_config.json',resolved)
    return resolved


def admitted(gpu, root):
    import torch
    from utils.diag_paper_clock_alignment import gpu_inventory
    io.require(gpu and ',' not in gpu and os.environ.get('CUDA_VISIBLE_DEVICES')==gpu and
               torch.cuda.is_available() and torch.cuda.device_count()==1, 'Explicitly bind one allocated GPU')
    matches = io.available_gpus(gpu_inventory(),gpu,gpu)
    member = matches[0]
    # This is the original A152/A154 threshold and a one-time check on the selected GPU.
    io.require(len(matches)==1 and min(member['free_bytes'],torch.cuda.mem_get_info(0)[0])>=6*1024**3 and
               shutil.disk_usage(root).free>=1024**3, 'P1 selected GPU needs 6 GiB free and 1 GiB result space')
    return dict(**member,name=torch.cuda.get_device_name(0),torch=str(torch.__version__),
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())


def validate_native(count, grid):
    p.panel.count_budget(count,len(grid),0,len(grid),grid)
    io.require(count['score_vjp_completed']==len(grid) and count['physical_vjp']==0,
               'Wrong score-input or network-external physical VJP budget')


def native_arm(cell, case, model, wave, kernel, arm, record, tick=None):
    """Run the frozen host plus its original scalar; insert only the A135 depth cap."""
    import torch
    from utils.diag_pigdm_noisy_r1 import fingerprint

    host, task = cell['host'],cell['task']
    grid = cell['grid']
    active = tuple(cell['positions'])
    steps = len(grid)
    n_before = steps-len(active)
    trace, entry = [], []
    rt = p.history.native({'case':{'task':task}},host)
    sync = torch.cuda.synchronize if str(model.device).startswith('cuda') else lambda:None
    grad = torch.autograd.grad
    with p.clock.counters(model.model) as counts:
        record['counts'] = counts
        p.native.initialize_counts(counts)
        counts.update(score_vjp_completed=0,physical_vjp=0,input_jvp_attempts=0)
        hooked = []

        def at_entry(_module, args):
            hooked[:] = [args[0]]
            if len(counts['calls'])==n_before+1:
                entry.append(fingerprint(args[0]))

        def audited_grad(*args,**kwargs):
            inputs = kwargs['inputs'] if 'inputs' in kwargs else args[1]
            same = inputs is hooked[0] or (isinstance(inputs,(list,tuple)) and len(inputs)==1
                                            and inputs[0] is hooked[0])
            io.require(same, 'Unexpected network-external autograd VJP for a blur FFT/convolution')
            res = grad(*args,**kwargs)
            counts['score_vjp_completed'] += 1
            return res

        def operation():
            y = protocol.observation(case['observation']['path'],case['observation_sha256']).to(model.device)
            op = p.parent.operator(host,case,model.device,kernel,counts)
            run = rt.run
            if arm!='SCALAR':
                view = p.panel.parent.ObservedResponse(op)
                depth = int(arm[1:])
                solve = p.screen.depth_function(depth)

                def refine(q,residual,alpha,scalar,t,_clean):
                    _,delta,row = solve(wave,view,dict(q=q,residual=residual,alpha=alpha,scalar=scalar,t=t),counts)
                    trace.append(dict(t=t,omega=scalar['weight'],gamma=scalar['gamma'],**row))
                    record['accepted_steps'] = record.get('accepted_steps',0)+row['updates']
                    return delta

                run = p.panel.native_instrument(rt,host,active,(),None,refine)
            if host=='pigdm':
                return run('A161_P1',model,op,y,case,'SHRINK',counts,progress=tick)
            return run(model,op,y,case,'SHRINK',cell['diffusion_config'],cell['dps_root'],counts,progress=tick)

        with model.model.register_forward_pre_hook(at_entry), patch.object(torch.autograd,'grad',audited_grad):
            (output, detail), seconds = p.clock.clocks(sync,operation)
        pairing = p.history.fingerprint(detail,p.shared.rng(),counts,host)
    validate_native(counts,grid)
    io.require(len(entry)==1 and detail['grid']==grid and
               len(detail['trace'])==steps and [x['t'] for x in detail['trace'] if 'weight' in x]==grid,
               'Missing original shrinkage/first intervention evidence')
    depth = 0 if arm=='SCALAR' else int(arm[1:])
    native_rows = {item['t']:item for item in detail['trace']}
    io.require([item['t'] for item in trace]==(list(active) if depth else []) and
               all(0<=item['updates']<=depth and item['stop'] in
                   ('iteration_budget','projected_gradient_tolerance') and
                   (item['omega'],item['gamma'])==(native_rows[item['t']]['weight'],native_rows[item['t']]['gamma'])
                   for item in trace), 'Physical trace or scalar target differs')
    io.require(torch.isfinite(output).all() and tuple(output.shape)==(1,3,256,256) and
               output.dtype==torch.float32, 'Nonfinite, undersized or non-FP32 native output')
    record.update(pairing=pairing,late_entry=entry[0],seconds=seconds,accepted_steps=sum(x['updates'] for x in trace))
    return output,detail['trace'],trace


def replay_drift(cell, case, arm, result):
    reference = case['metrics'][arm]
    drift = {key:abs(score(result,key)-score(reference,key)) for key in METRICS}
    same_state = None
    if cell['host']=='dps':
        captured = {k:v for k,v in result['pairing'].items() if k not in ('grid','calls')}
        saved = {k:v for k,v in case['pairing'].items() if k not in ('grid','calls')}
        same_state = result['late_entry']==case['late_entry'] and captured==saved
    return dict(source=case['archive_run'], arm=arm, drift=drift, limits=protocol.REPLAY_LIMIT,
                same_historical_entry_rng=same_state,
                metric_pass=all(drift[k]<=protocol.REPLAY_LIMIT[k] for k in METRICS),
                counts_as_formal=arm in cell['arms'], historical_quality_reused=False)


def score(record,key):
    return record[key] if key=='raw_mse' else record['quality'][key]


def run_case(root, cell, case, model, wave, kernel, gpu, state):
    import torch
    host, task = cell['host'],cell['task']
    cell_id = f'{host}_{task}'
    folder = root/'cases'/cell_id/case['image_id']
    folder.mkdir(parents=True)
    row = dict(cell=cell_id,case=case,status='running',arms={},replay=[])
    state['attempts'].append(row)
    journal = folder/'run.json'
    try:
        target = protocol.truth(host,case['image'])
        depths = cell['arms'][1:]
        offset = (int(case['image_id'])-20)%len(depths)
        order = ['SCALAR', *depths[offset:], *depths[:offset]]
        if case['image_id']=='00020':
            order = list(dict.fromkeys([*cell['replay_arms'],*order]))
        for arm in order:
            state.update(arm=arm,operation='sample')
            result = row['arms'][arm] = dict(status='running',use='formal' if arm in cell['arms'] else 'replay_only')
            io.write(journal,row)
            def progress(step, _count):
                if step%(50 if host=='pigdm' else 250)==0:
                    print('A161 P1 STEP',cell_id,case['image_id'],arm,step,flush=True)
            try:
                with p.confirmed.gpu_samples(gpu) as samples:
                    output,native,physical = native_arm(cell,case,model,wave,kernel,arm,result,progress)
                if arm!='SCALAR':
                    scalar = row['arms']['SCALAR']
                    io.require((result['late_entry'],result['pairing'])==(scalar['late_entry'],scalar['pairing']),
                               'Same-batch scalar differs in entry value or RNG')
                result.update(**p.bridge.output_metrics(output,target),status='complete',
                              gpu_samples=samples,timing_status=p.confirmed.timing_status(samples),
                              observation_sha256=case['observation_sha256'])
                io.require(all(math.isfinite(score(result,key)) for key in METRICS), 'Nonfinite P1 metric')
                path = folder/f'{arm}_trace.json'
                io.write(path,dict(native=native,physical=physical))
                result['trace'] = protocol.asset(path)
                if case['image_id']=='00020' and arm in cell['replay_arms']:
                    row['replay'].append(replay_drift(cell,case,arm,result))
                print('A161 P1 ARM',cell_id,case['image_id'],arm,result['quality'],flush=True)
            except BaseException as error:
                result.update(status='failed',error=repr(error))
                if hasattr(error,'trace'):
                    io.write(folder/f'{arm}_failure_trace.json', error.trace)
                raise
            finally:
                io.write(journal,row)
        row['status'] = 'complete'
    except BaseException as error:
        row.update(status='failed',error=repr(error))
        raise
    finally:
        io.write(journal,row)
    return row


def production(args, root, resolved, gate, state):
    import torch
    from modules.diffusion_model import FFHQDiffusionModel
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters

    host,_ = protocol.PRESETS[args.preset]
    state['operation'] = 'target_device_admission'
    device = admitted(args.gpu,root)
    gate['device'] = device
    gate['target'] = {}
    checkpoint = resolved['checkpoint']
    protocol.asset(checkpoint['path'],checkpoint['sha256'])
    io.require(resolved['model_config']==FFHQDiffusionModel.MODEL_CONFIG and
               resolved['model_library']==protocol.verify_model_library(), 'P1 denoiser dependencies drifted')
    for name in ('backbone','calibration'):
        weight = resolved['metrics'][name]
        protocol.asset(weight['path'],weight['sha256'])
    kernels = {}
    with precision('LEGACY_IEEE'):
        for cell in resolved['cells']:
            cell_id = f'{host}_{cell["task"]}'
            kernels[cell_id] = protocol.kernel_array(cell['kernel'])
            for case in cell['cases']:
                state.update(cell=cell_id,case=case['key'],operation='target_operator_and_observation_gate')
                protocol.asset(case['image'],case['image_sha256'])
                y = protocol.observation(case['observation']['path'],case['observation_sha256'])
                gate['target'][case['key']] = protocol.adjoint_and_observation(
                    cell,case,kernels[cell_id],'cuda:0',y)
                io.write(root/'gate.json',gate)
                print('A161 P1 TARGET',cell_id,case['image_id'],gate['target'][case['key']],flush=True)
        state.update(cell=None,case=None,operation='load_model')
        model = FFHQDiffusionModel(ckpt_path=checkpoint['path'],device='cuda:0')
        model.model.eval()
        io.require({value.dtype for value in model.model.parameters()}=={torch.float32},'P1 requires FP32')
        wave = OrthogonalDWT2D(wave='db4',level=3).to(model.device)
        dps_scope = p.native.dps_reference_scope() if host=='dps' else nullcontext()
        with frozen_network(model.model), input_vjp_parameters(model.model),dps_scope:
            for cell in resolved['cells']:
                cell_id = f'{host}_{cell["task"]}'
                for case in cell['cases']:
                    state.update(cell=cell_id,case=case['key'],arm=None,operation='case')
                    run_case(root,cell,case,model,wave,kernels[cell_id],device['uuid'],state)
                    emit(root,resolved,state,gate,'running',terminal=False)
    state.update(cell=None,case=None,arm=None,operation='validate_cell_budget')
    planned = resolved['budget']
    actual = attempt_cost(state['attempts'])
    for phase,budget in (('formal',planned['formal']),('replay_only',planned['additional_replay'])):
        counts = actual[phase]
        io.require(counts['forward_attempts']==counts['forwards']==counts['input_vjp_attempts']
                   ==counts['score_vjp_completed']==budget and counts['physical_vjp']==0,
                   f'P1 {phase} budget differs')


def attempt_cost(attempts):
    by_role = {role:dict.fromkeys(COSTS,0) for role in ('formal','replay_only')}
    for row in attempts:
        for arm in row['arms'].values():
            for name,count in arm.get('counts',{}).items():
                if name in COSTS:
                    by_role[arm['use']][name] += count
    return by_role


def csv_rows(path, rows):
    if rows:
        temp = path.with_suffix('.tmp')
        with temp.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)


def emit(root,resolved,state,gate,status,error=None,terminal=True):
    absolute,paired,groups = [],[],{}
    completed = [row for row in state['attempts'] if row['status']=='complete']
    for row in completed:
        cell = row['cell']
        case = row['case']
        formal = {name:value for name,value in row['arms'].items() if value['use']=='formal'}
        identity = dict(cell=cell,image_id=case['image_id'],image_sha256=case['image_sha256'],
                        observation_sha256=case['observation_sha256'], execution_commit=resolved['code']['commit'])
        for name,arm in formal.items():
            absolute.append(dict(**identity,arm=name,**{k:score(arm,k) for k in METRICS},
                                 seconds=arm['seconds'],timing_status=arm['timing_status'],
                                 accepted_steps=arm['accepted_steps'],source='A161_same_batch'))
        ordered = sorted(formal,key=lambda name:0 if name=='SCALAR' else int(name[1:]))
        for reference,candidate in itertools.combinations(ordered,2):
            a,b = formal[reference],formal[candidate]
            paired.append(dict(**identity,reference=reference,candidate=candidate,
                **{k:score(b,k)-score(a,k) for k in METRICS},same_batch_time_ratio=b['seconds']/a['seconds']))
    for key,items in itertools.groupby(sorted(paired,key=lambda r:(r['cell'],r['reference'],r['candidate'])),
                                        key=lambda r:(r['cell'],r['reference'],r['candidate'])):
        cell,ref,cand = key
        rows = list(items)
        delta = {metric:mean(row[metric] for row in rows) for metric in METRICS}
        wins = sum(row['psnr']>0 for row in rows)
        groups.setdefault(cell,[]).append(dict(reference=ref,candidate=cand,images=len(rows),delta=delta,
            psnr_wins=wins, worst_image=min(rows,key=lambda row:row['psnr'])['image_id'],
            same_batch_mean_ratio=mean(row['same_batch_time_ratio'] for row in rows),
            passes_joint=len(rows)==10 and wins>=7 and delta['psnr']>=.1 and delta['ssim']>=0 and delta['lpips']<=0,
            historic_cross_batch_time_ratio=None))
    csv_rows(root/'absolute.csv',absolute)
    csv_rows(root/'paired.csv',paired)
    cost = attempt_cost(state['attempts'])
    report = dict(experiment='A161',phase='p1',preset=state['preset'],status=status,error=error,
                  operation=state.get('operation'),active_cell=state.get('cell'),active_case=state.get('case'),
                  active_arm=state.get('arm'), completed_cases=len(completed),planned_cases=20,groups=groups,
                  attempted_cost=cost,budget=resolved.get('budget'),historical_quality_arms_used=0,
                  replay=[dict(case=row['case']['key'],cell=row['cell'],comparisons=row['replay'])
                          for row in state['attempts'] if row['replay']],
                  verification_cost={phase:{k:sum(row[k] for row in rows) for k in ('H','Ht','physical_vjp','score_forwards')}
                    for phase,rows in (
                        ('cpu',[row for v in gate.get('binding',{}).values() for row in v['case_gates'].values()]),
                        ('target',list(gate.get('target',{}).values())))},
                  attempt_cost_may_be_lower_bound=(status=='failed'))
    if terminal:
        name = 'preflight_summary.json' if status=='preflight_passed' else 'summary.json'
        io.write(root/name,report)
        if name=='summary.json':
            io.write(root/'SUMMARY.txt',report)
    else:
        io.write(root/'progress.json',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('preset',choices=tuple(protocol.PRESETS))
    parser.add_argument('phase',choices=('preflight','run'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--gpu')
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--parent-results',type=Path,default=DEFAULT_RESULTS)
    parser.add_argument('--images',type=Path,default=Path('/home/lzy/FFHQ/00000/00000'))
    args = parser.parse_args()
    root = args.root.resolve()/args.preset
    root.parent.mkdir(parents=True,exist_ok=True)
    with exclusive(root.parent/(args.preset+'.lock')):
        gatefile,statusfile = root/'gate.json',root/'status.json'
        if args.phase=='preflight':
            root.mkdir()
            gate = {}
        else:
            gate = io.read(gatefile)
            io.require(io.read(statusfile)['status']=='preflight_passed' and gate['preflight']=='passed',
                       'P1 requires its successful preflight and a fresh formal attempt')
        state = dict(preset=args.preset,attempts=[],operation='setup')
        resolved = {}
        status = 'failed'
        error = None
        statusrow = dict(phase=args.phase,preset=args.preset,status='running',start_unix=time.time())
        io.write(statusfile,statusrow)
        try:
            identity = code_identity()
            if args.phase=='preflight':
                io.write(root/'resolved_config.json',dict(code=identity,status='binding',preset=args.preset))
                resolved = preflight(args,root,gate,state)
            else:
                resolved = io.read(root/'resolved_config.json')
                io.require(resolved['code']==identity and resolved['preset']==args.preset,
                           'P1 executable or selected preset differs from preflight')
                production(args,root,resolved,gate,state)
            status = 'preflight_passed' if args.phase=='preflight' else 'complete'
            gate[args.phase] = 'passed'
        except BaseException as exc:
            error = repr(exc)
            statusrow['traceback'] = traceback.format_exc()
            gate[args.phase] = 'failed'
            raise
        finally:
            statusrow.update(status=status,error=error,end_unix=time.time())
            io.write(statusfile,statusrow)
            io.write(gatefile,gate)
            emit(root,resolved,state,gate,status,error)
    print('A161 P1',args.preset,status,root,flush=True)


if __name__=='__main__':
    main()
