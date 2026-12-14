"""A161 stage runner. CPU preflight and explicitly selected production are separate."""
import argparse
import csv
import gc
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import platform
import shutil
from statistics import mean
import subprocess
import sys
from time import perf_counter
import traceback

PROJECTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECTS), str(PROJECTS.parent)]

from utils import a161_imagenet as p0
from utils import paper_clock_alignment as rules
from utils.a54_session import exclusive

DEFAULT_ROOT = Path('/data0/lzy/ZAPS-results/diag_a161_paper_table_completion')
BASE = '2a5932525c5933547c374c81c928bffcf9de15f6'
COSTS = ('forwards', 'forward_attempts', 'optimizer_backward_attempts', 'optimizer_backward_completed',
         'input_vjp_attempts', 'input_jvp_attempts', 'physical_vjp_attempts', 'physical_vjp_completed',
         'base_H_actions', 'base_adjoint_actions', 'physical_backend_forwards', 'dwt_analysis', 'dwt_synthesis')
PLANNED_CASES = len(p0.TASKS) * len(p0.a114.IMAGES)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECTS.parent, text=True).strip()


def code_identity():
    commit = git('rev-parse', 'HEAD')
    rules.require(git('merge-base', BASE, commit) == BASE and
                  not git('status', '--porcelain', '--untracked-files=no'),
                  'A161 requires a clean tracked checkout descended from A154')
    return dict(commit=commit, tree=git('rev-parse', 'HEAD^{tree}'), baseline=BASE)


def environment():
    import torch
    return dict(python=sys.version, torch=str(torch.__version__), platform=platform.platform(),
                platform_node=platform.node(), torch_threads=torch.get_num_threads(),
                cpu_threads=os.environ.get('OMP_NUM_THREADS'), cuda_build=torch.version.cuda)


def time_utc():
    return datetime.now(timezone.utc).isoformat()


def preflight_p0(args, root, gates, execution):
    import torch
    from modules.diffusion_model import ImageNetDiffusionModel
    from modules.main_single import load_image_as_tensor
    rules.require(shutil.disk_usage(root).free >= 3*1024**3, 'Need at least 3 GiB free for P0 artifacts')
    evidence, gates['a114_regression'] = p0.archived_regression()
    rules.write(root/'gate.json', gates)
    checkpoint = p0.file_id(args.checkpoint, evidence['checkpoint']['sha256'])
    gates['checkpoint'] = checkpoint
    cases = p0.image_cases(args.imagenet_dir, list(p0.TASKS), evidence)
    gates['images'] = dict(status='passed', count=len(evidence['images']))
    gates['model_library'] = p0.model_library(evidence)
    gates['observations'] = {}
    rules.write(root/'gate.json', gates)
    gates['metrics'] = p0.metric_gate(load_image_as_tensor(cases[0]['image']))
    for case in cases:
        execution.update(operation='cpu_observation_gate', active_case=case['key'])
        truth = load_image_as_tensor(case['image'])
        rules.require(tuple(truth.shape)==(1,3,256,256) and truth.dtype==torch.float32,
                      f'Image loader changed for {case["key"]}')
        payload, obs, gate = p0.observation(case, truth)
        path = root/'observations'/f'{case["key"]}.pt'
        path.parent.mkdir(exist_ok=True)
        torch.save(payload, path)
        case['observation'] = dict(artifact=p0.file_id(path), **obs)
        gates['observations'][case['key']] = gate
        rules.write(root/'gate.json', gates)
    cfg = dict(experiment='A161', stage='p0', status='frozen', sources=dict(
        classification='实验方案; A114 historical references are GitHub archives',
        evidence=gates['a114_regression']['source'], archived_run=evidence['parent_archive'],
        historical_sr=evidence['sr_reference'], card_v2_sha256=evidence['card_v2_sha256']),
        checkpoint=checkpoint, model_config=ImageNetDiffusionModel.MODEL_CONFIG,
        model_library=gates['model_library'], diffusion=dict(steps=1000, schedule='linear',
                                                            beta_start=1e-4, beta_end=.02),
        code=code_identity(), cpu_environment=environment(), cases=cases,
        grid=evidence['grid'], arms=list(p0.ARMS), samplers={task:p0.config(task) for task in p0.TASKS},
        operators=p0.OPERATORS, sigma=.05, observation_domain='model-domain [-1,1] clean, unclipped additive noise',
        sr_audit=dict(first_gram_fp32_envelope=p0.SR_PAIR_RTOL,
                      repeat_count=p0.SR_REPEAT_COUNT, repeat_relative_l2_tolerance=p0.SR_REPEAT_RTOL),
        noise_protocol='independent seeded FP32 CPU mask and noise; full RGB noise for inpainting by A102',
        truth_protocol='A114 load_image_as_tensor RGB, verified 256x256 PNG, its same-size Lanczos path; used for fixed observation and offline evaluation',
        clock_scope='synchronized network segment including construction of ZAPS and Adam, excluding operator construction, metrics and I/O',
        budget=dict(forwards=7200, optimizer_backwards=240, score_input_vjp=0, score_input_jvp=0,
                    method_equivalent_per_arm=dict(forwards=300, optimizer_backwards=10),
                    archived_regression=dict(forwards=0, optimizer_backwards=0)))
    rules.write(root/'resolved_config.json', cfg)


def checked_observation(case):
    import torch
    reference = case['observation']
    artifact = reference['artifact']
    p0.file_id(artifact['path'], artifact['sha256'])
    payload = torch.load(artifact['path'], map_location='cpu', weights_only=True)
    rules.require(set(payload) == {'y','mean','mask','standard_noise'}, 'Observation payload schema differs')
    for name, value in payload.items():
        rules.require((p0.tensor_id(value) if value is not None else None) == reference[name],
                      f'Frozen {case["key"]} {name} changed')
    p0.file_id(case['image'], case['image_sha256'])
    return payload


def verify_outputs(row, cfg, case, folder):
    rules.require(row['case'] == case and row['status'] == 'complete' and
                  row['observation'] == case['observation'] and set(row['arms']) == set(p0.ARMS),
                  f'Incomplete or mismatched case. Retained at {folder}')
    grid = cfg['grid'][::-1]
    sr = case['task'] == 'super_resolution'
    if sr:
        rules.require(row['pairing']['sr_first_gram']['status'] == 'passed',
                      f'Saved SR first Gram audit did not pass: {case["key"]}')
    p0.validate_counts(row['counts']['prefix'], 270, 9, grid, sr)
    for arm in p0.ARMS:
        p0.validate_counts(row['counts'][arm], 30, 1, grid, sr)
        rules.require(all(math.isfinite(row['arms'][arm]['metrics'][k]) for k in p0.METRICS),
                      f'Invalid stored metrics: {case["key"]}/{arm}')
    for name, sha in row['artifacts'].items():
        p0.file_id(folder/name, sha)


def csv_file(path, rows):
    if rows:
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def qualify(pairs):
    delta = {k:mean(row[k] for row in pairs) for k in p0.METRICS}
    wins = sum(row['psnr'] > 0 for row in pairs)
    return dict(mean_delta=delta, psnr_wins=wins, worst_psnr=min(pairs, key=lambda row:row['psnr']),
                passes_joint_quality=len(pairs)==10 and wins>=7 and delta['psnr']>=.1 and
                delta['ssim']>=0 and delta['lpips']<=0)


def attempt_cost(rows):
    return {key: sum(count.get(key, 0) for row in rows for count in row.get('counts', {}).values())
            for key in COSTS}


def p0_report(root, cfg, rows):
    absolute, paired, groups = [], [], {}
    for row in rows:
        case = row['case']
        identifiers = dict(task=case['task'], image_id=case['image_id'], image_sha256=case['image_sha256'],
            observation_sha256=case['observation']['y']['sha256'], source='A161 same-cell',
            execution_commit=cfg['code']['commit'], parent_archive=cfg['sources']['archived_run'])
        for arm, val in row['arms'].items():
            absolute.append(dict(**identifiers, arm=arm, **val['metrics'],
                accepted_direction_steps=val['accepted_direction_steps'], metric_seconds=val['metric_seconds'],
                method_seconds=val['method_equivalent_seconds'], suffix_seconds=val['suffix_seconds'],
                device_uuid=row.get('device_uuid'), timing_status=row.get('timing_status')))
        for cand, ref in p0.COMPARE:
            a, b = row['arms'][cand]['metrics'], row['arms'][ref]['metrics']
            paired.append(dict(**identifiers, candidate=cand, reference=ref,
                               **{k:a[k]-b[k] for k in p0.METRICS}))
    for task in p0.TASKS:
        cases = [row for row in rows if row['case']['task']==task]
        if cases:
            groups[task] = dict(images=len(cases), table_ready=len(cases)==10,
                means={arm:{k:mean(row['arms'][arm]['metrics'][k] for row in cases) for k in p0.METRICS}
                       for arm in p0.ARMS},
                comparisons=[dict(candidate=a, reference=b,
                                  **qualify([row for row in paired if
                                             (row['task'],row['candidate'],row['reference'])==(task,a,b)]))
                             for a,b in p0.COMPARE])
    csv_file(root/'absolute.csv', absolute)
    csv_file(root/'paired.csv', paired)
    cost = attempt_cost(rows)
    if len(rows)==PLANNED_CASES:
        rules.require(cost['forwards']==cost['forward_attempts']==7200 and
                      cost['optimizer_backward_attempts']==cost['optimizer_backward_completed']==240 and
                      cost['input_vjp_attempts']==cost['input_jvp_attempts']==0, 'P0 total budget differs')
    progress = dict(stage='p0', status='running', completed_cases=len(rows), planned_cases=PLANNED_CASES,
                    groups=groups, counts=cost, measure_seconds=sum(a['metric_seconds'] for a in absolute),
                    clock_scope=cfg['clock_scope'])
    rules.write(root/'progress.json', progress)


def finalize_p0(root, journal, execution, gates):
    progress = root/'progress.json'
    summary = rules.read(progress) if progress.is_file() else {}
    failed = journal['status'] == 'failed'
    failed_row = execution['failed_row']
    rows = execution['rows']
    repeat_costs = [row['sr_repeat']['costs'] for row in gates.get('target_operator_gates', {}).values()
                    if 'costs' in row.get('sr_repeat', {})]
    repeat_keys = ('denoiser_forwards', 'optimizer_backwards', 'score_input_vjp', 'score_input_jvp',
                   'physical_backend_forwards', 'physical_vjp_attempts', 'physical_vjp_completed')
    summary.update(stage=journal['stage'], phase=journal['phase'], status=journal['status'],
                   finished=journal['finished'], error=journal.get('error'),
                   failed_operation=execution['operation'] if failed else None,
                   failed_case=execution['active_case'] if failed else None,
                   completed_cases=len(rows), planned_cases=PLANNED_CASES,
                   counts=attempt_cost(rows),
                   failed_case_attempted_counts=(dict(case=failed_row['case']['key'],
                                                      counts=attempt_cost([failed_row]))
                                                 if failed_row is not None else None),
                   cumulative_attempt_counts=attempt_cost(rows + ([failed_row] if failed_row is not None else [])),
                   target_sr_repeat_validation_counts={key:sum(row[key] for row in repeat_costs)
                                                       for key in repeat_keys},
                   cost_is_lower_bound_on_failure=failed)
    if journal['status'] == 'preflight_passed':
        rules.write(root/'preflight_summary.json', summary)
    else:
        rules.write(root/'summary.json', summary)
        rules.write(root/'SUMMARY.txt', summary)


def admitted(gpu, dataset):
    import torch
    from utils.diag_paper_clock_alignment import gpu_inventory, resource
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    rules.require(visible and visible == gpu and ',' not in visible and
                  torch.cuda.is_available() and torch.cuda.device_count()==1,
                  'CUDA unavailable or CUDA_VISIBLE_DEVICES does not expose one explicitly assigned GPU')
    uuid = rules.available_gpus(gpu_inventory(), visible, visible)[0]['uuid']
    info = resource(uuid, dataset)
    rules.require(info['admitted'] and torch.cuda.mem_get_info(0)[0]>=rules.MIN_FREE[dataset],
                  f'GPU capacity or admission failed: {info}')
    return dict(**info, torch_device=torch.cuda.get_device_name(0), **environment())


def production_p0(args, root, cfg, gates, execution, experiment=None):
    """Run the same P0 target gates, model loader and shared-prefix sampler for both stages."""
    import torch
    from modules.diffusion_model import FFHQDiffusionModel, ImageNetDiffusionModel
    from modules.main_single import load_image_as_tensor
    from utils.a67_model_freeze import frozen_network
    from utils.diag_a152_dps_depth_confirmation import gpu_samples, timing_status
    from utils.historical_ffhq_runtime import precision

    if experiment is None and args.stage == 'anchor':
        from utils import diag_a161_scalar_anchor as experiment
    paired = experiment is not None
    cells = cfg['cells'] if paired else [dict(dataset='imagenet', cases=cfg['cases'])]
    checkpoints = cfg['checkpoints'] if paired else dict(imagenet=cfg['checkpoint'])
    models = dict(imagenet=ImageNetDiffusionModel, ffhq=FFHQDiffusionModel)
    samplers = cfg['models'] if paired else dict(imagenet=cfg['model_config'])
    rules.require(all(samplers[name] == models[name].MODEL_CONFIG for name in checkpoints) and
                  cfg['model_library'] == p0.model_library(rules.read(p0.EVIDENCE)),
                  'Model config or imported model library differs from CPU preflight')
    if paired:
        from importlib.metadata import version
        rules.require(all(version(k) == v for k,v in cfg['software'].items()), 'CPU/GPU environments differ')
    execution.update(operation='target_admission', active_case=None)
    devices = {name: admitted(args.gpu, name) for name in checkpoints}
    gates['device'] = devices if paired else devices['imagenet']
    gpu_gates = gates.setdefault('target_operator_gates', {})
    rows = execution['rows']
    for asset in ('backbone', 'calibration'):
        fingerprint = gates['metrics'][asset]
        p0.file_id(fingerprint['path'], fingerprint['sha256'])

    for dataset, checkpoint in checkpoints.items():
        device = devices[dataset]
        todo = []
        for cell in (cell for cell in cells if cell['dataset'] == dataset):
            kernel = experiment.load_kernel(cell['kernel']) if paired else None
            build = experiment.runtime.make_operator if paired else p0.operator
            for index, case in enumerate(cell['cases']):
                execution.update(operation='target_operator_gate', active_case=case['key'])
                truth = load_image_as_tensor(p0.file_id(case['image'], case['image_sha256'])['path'])
                target_gate = gpu_gates[case['key']] = dict(status='running', observation_calls={})
                try:
                    with precision('LEGACY_IEEE'):
                        if paired and dataset == 'ffhq':
                            tensors, meta = experiment.observation(case, truth, kernel, 'cuda:0',
                                                                    target_gate['observation_calls'])
                            experiment.store_observation(root, case, tensors, meta)
                        payload = checked_observation(case)
                        op = build(case, 'cuda:0', payload['mask'], kernel=kernel)
                        exact = getattr(op, 'base', op)
                        full_gate = not paired or index == 0
                        if full_gate:
                            if paired:
                                with experiment.operator_ledger(exact, target_gate.setdefault('exact_calls', {})):
                                    gate = p0.operator_gate(exact, truth.to('cuda:0'))
                                target_gate['exact_adjoint'] = gate
                            else:
                                gate = p0.operator_gate(exact, truth.to('cuda:0'))
                                target_gate.update(gate)
                        if dataset == 'imagenet':
                            if paired:
                                with experiment.operator_ledger(exact, target_gate.setdefault('agreement_calls', {})):
                                    comparison = exact.H(truth.to('cuda:0')).cpu()
                            else:
                                comparison = exact.H(truth.to('cuda:0')).cpu()
                            err = p0.rel_error(comparison, payload['mean'])
                            target_gate['cpu_observation_relative_error'] = err
                            rules.require(err <= p0.TOL, f'CPU and target H observations differ: {case["key"]}: {err}')
                        if case['task'] == 'super_resolution':
                            residual = (payload['y'] - payload['mean']).to('cuda:0')
                            repeat = target_gate['sr_repeat'] = {}
                            p0.sr_repeat_adjoint_gate(exact, residual, repeat)
                    target_gate['status'] = 'passed'
                except BaseException:
                    target_gate.update(status='failed', cost_is_lower_bound=True)
                    raise
                finally:
                    rules.write(root/'gate.json', gates)
                folder = root/'cases'/case['key']
                if folder.exists():
                    execution['operation'] = 'verify_saved_case'
                    row = rules.read(folder/'run.json')
                    rules.require(not paired, 'Paired runs do not overwrite previous attempts')
                    verify_outputs(row, cfg, case, folder)
                    rows.append(row)
                else:
                    todo.append((cell, case, folder, kernel, index))
        if not todo:
            continue
        execution.update(operation='load_model', active_case=None)
        p0.file_id(checkpoint['path'], checkpoint['sha256'])
        model = models[dataset](ckpt_path=checkpoint['path'], device='cuda:0')
        model.model.eval()
        rules.require({p.dtype for p in model.model.parameters()} == {torch.float32} and
                      not model.MODEL_CONFIG['use_fp16'], 'A161 model must be FP32')
        with frozen_network(model.model):
            for cell, case, folder, kernel, index in todo:
                execution.update(operation='reconstruct_case', active_case=case['key'])
                folder.mkdir(parents=True)
                start = perf_counter()
                try:
                    adapter = None
                    if paired:
                        previous = (experiment.imagenet_artifacts(Path(cfg['imagenet_parent']), case)
                                    if dataset == 'imagenet' and case['task'] == 'super_resolution' and index == 0
                                    else {})
                        adapter = experiment.sampler_adapter(cell, case, cfg, previous.get('prefix', {}).get('path'))
                        torch.cuda.reset_peak_memory_stats()
                    with gpu_samples(device['uuid']) as samples:
                        row = p0.sample_case(case, folder, load_image_as_tensor(case['image']),
                                             checked_observation(case), model, case['observation'],
                                             kernel=kernel, experiment=adapter)
                    row.update(device_uuid=device['uuid'], device_environment=device,
                               gpu_samples=samples, timing_status=timing_status(samples))
                    if paired:
                        row.update(traces=adapter.traces, wall_seconds=perf_counter()-start,
                                   gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                   gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                   observation_calls=gpu_gates[case['key']]['observation_calls'])
                        experiment.finish_case(root, cell, row, adapter)
                    else:
                        verify_outputs(row, cfg, case, folder)
                    rules.write(folder/'run.json', row)
                except BaseException:
                    file = folder/'run.json'
                    row = rules.read(file) if file.exists() else dict(case=case, phase=execution['operation'])
                    row.update(status='failed', cost_is_lower_bound=True, traceback=traceback.format_exc())
                    execution['failed_row'] = row
                    rules.write(file, row)
                    raise
                rows.append(row)
                execution['operation'] = 'record_progress'
                if not paired:
                    p0_report(root, cfg, rows)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    execution.update(operation='verify_budget', active_case=None)
    if paired:
        experiment.verify_budget(rows, attempt_cost(rows))
    else:
        p0_report(root, cfg, rows)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('p0','anchor','sr-diag-k248','anchored-subband','sign-projection','alpha-diag',
                                      'mechanism-ablation','imagenet-depth-complete'))
    ap.add_argument('phase', choices=('preflight','run'))
    ap.add_argument('--root', type=Path, required=True, help=f'Run directory under {DEFAULT_ROOT}')
    ap.add_argument('--gpu')
    ap.add_argument('--imagenet-dir', type=Path, default=p0.a114.DATA)
    ap.add_argument('--checkpoint', type=Path, default=p0.a114.CHECKPOINT)
    from utils.diag_a161_scalar_anchor import PRESETS
    ap.add_argument('--pin')
    ap.add_argument('--preset', choices=(*PRESETS, 'imagenet-sr-motion', 'motion-ablation', 'imagenet-gblur-inpaint'),
                    default='sr')
    ap.add_argument('--ffhq-dir', default='/home/lzy/FFHQ/00000/00000')
    ap.add_argument('--imagenet-checkpoint')
    ap.add_argument('--ffhq-checkpoint')
    ap.add_argument('--motion-kernel')
    ap.add_argument('--motion-parent', type=Path)
    ap.add_argument('--a171-a114-parent', type=Path)
    ap.add_argument('--imagenet-parent')
    ap.add_argument('--a157-parent', type=Path)
    ap.add_argument('--ffhq-motion-kernel')
    return ap


def main():
    args = parser().parse_args()
    stage_dir = args.stage
    parent = args.root.resolve()
    paired = stage_dir != 'p0'
    if stage_dir == 'anchor':
        from utils import diag_a161_scalar_anchor as experiment
    elif stage_dir == 'sr-diag-k248':
        from utils import diag_a161_sr_diag_k248 as experiment
    elif stage_dir == 'anchored-subband':
        from utils import diag_a162_anchored_subband as experiment
    elif stage_dir == 'sign-projection':
        from utils import diag_a163_sign_projection as experiment
    elif stage_dir == 'alpha-diag':
        from utils import diag_a164_alpha_diag as experiment
    elif stage_dir == 'mechanism-ablation':
        from utils import diag_a170_mechanism_ablation as experiment
    elif stage_dir == 'imagenet-depth-complete':
        from utils import diag_a171_imagenet_depth_complete as experiment
    root = parent if paired else parent/stage_dir
    parent.mkdir(parents=True, exist_ok=True)
    with exclusive(parent/f'{stage_dir}.lock'):
        status = root/'status.json'
        gatefile = root/'gate.json'
        if args.phase=='preflight':
            if paired:
                rules.require(not status.exists(), 'Use a fresh result directory')
            else:
                root.mkdir()
            gates = dict(status='checking', stage=args.stage)
        else:
            gates = rules.read(gatefile)
            previous = rules.read(status)
            allowed = ('preflight_passed',) if paired else ('preflight_passed','complete')
            rules.require(gates.get('preflight')=='passed' and previous['status'] in allowed,
                          'Preflight or previous production failed. Preserve it and choose a new run ID.')
        journal = dict(experiment={'anchored-subband': 'A162', 'sign-projection': 'A163', 'alpha-diag': 'A164',
                                   'mechanism-ablation': 'A170', 'imagenet-depth-complete': 'A171'}.get(stage_dir, 'A161'),
                       stage=args.stage, phase=args.phase,
                       started=time_utc(), status='running')
        execution = dict(rows=[], failed_row=None, operation='setup', active_case=None)
        rules.write(status, journal)
        begin = perf_counter()
        cfg = {}
        try:
            identity = code_identity()
            print(f'{journal["experiment"]} {args.stage.upper()} {args.phase.upper()} {root}', flush=True)
            if paired:
                rules.require(args.pin == identity['commit'], 'Paired execution requires the fixed reviewed SHA')
            if stage_dir in ('sr-diag-k248', 'anchored-subband', 'sign-projection', 'alpha-diag', 'mechanism-ablation',
                             'imagenet-depth-complete'):
                experiment.validate_identity(args, identity, git)
            if args.phase=='preflight' and paired:
                experiment.prepare(args, root, gates, execution, identity)
                journal['config_sha256'] = rules.digest(root/'resolved_config.json')
            elif args.phase=='preflight':
                rules.write(root/'resolved_config.json', dict(experiment='A161', stage='p0', status='qualifying',
                    code=identity, checkpoint=str(args.checkpoint.resolve()),
                    imagenet_dir=str(args.imagenet_dir.resolve()), arms=list(p0.ARMS), operators=p0.OPERATORS))
                preflight_p0(args, root, gates, execution)
            else:
                cfg = rules.read(root/'resolved_config.json')
                rules.require(cfg['code']==identity, 'Frozen executable identity changed')
                if paired:
                    rules.require(cfg['preset'] == args.preset and
                                  rules.digest(root/'resolved_config.json') == previous['config_sha256'],
                                  'Frozen preset or configuration changed after CPU preflight')
                    journal['config_sha256'] = previous['config_sha256']
                    journal['cpu_preflight_seconds'] = previous['wall_seconds']
                if previous['status']=='complete':
                    for case in cfg['cases']:
                        execution.update(operation='verify_saved_case', active_case=case['key'])
                        folder = root/'cases'/case['key']
                        row = rules.read(folder/'run.json')
                        verify_outputs(row, cfg, case, folder)
                        execution['rows'].append(row)
                else:
                    if paired:
                        production_p0(args, root, cfg, gates, execution, experiment)
                    else:
                        production_p0(args, root, cfg, gates, execution)
            gates['status'] = 'passed'
            gates[args.phase] = 'passed'
            journal.update(status='preflight_passed' if args.phase=='preflight' else 'complete', finished=time_utc())
        except BaseException as error:
            gates.update(status='failed', error=repr(error))
            gates[args.phase] = 'failed'
            journal.update(status='incomplete' if paired else 'failed', error=repr(error),
                           traceback=traceback.format_exc(), finished=time_utc())
            raise
        finally:
            journal['wall_seconds'] = perf_counter() - begin
            rules.write(status, journal)
            rules.write(gatefile, gates)
            if paired and journal['status'] != 'preflight_passed':
                failed = execution['failed_row']
                rows = [experiment.summary_row(row) for row in execution['rows'] + ([failed] if failed else [])]
                report = dict(journal, phase=execution['operation'], case=execution['active_case'],
                              preset=args.preset, pin=args.pin, gpu=gates.get('device'),
                              gates=experiment.gate_summary(gates))
                experiment.summarize(root, report, rows, cfg)
            elif not paired:
                finalize_p0(root, journal, execution, gates)
    print(journal['experiment'], journal['status'], root, flush=True)


if __name__=='__main__':
    main()
