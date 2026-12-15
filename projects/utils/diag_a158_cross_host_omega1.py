"""A158: pair the unshrunk native scalar and physical K1 on the frozen blur cells."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
import math
from pathlib import Path
import shutil
import statistics
import time
from types import FunctionType, SimpleNamespace

from utils import a156_frozen_scalar_evidence as evidence
from utils import a156_frozen_scalar_runtime as target
from utils.a54_session import exclusive

a154, files, panel, clock = target.a154, target.files, target.panel, target.clock
a152, parent, native = a154.confirmed, a154.parent, a154.native
history, shared = a154.history, a154.shared
BASE = '0c762c4671a5bc1bad5e29cc1056ba33cd1748ae'
ROOT = a154.ROOT.with_name('diag_a158_cross_host_omega1')
IMAGES = Path('/home/lzy/FFHQ/00000/00000')
SOURCES = dict(a102=Path(parent.zaps.rules.ROOT), a149=parent.ROOT, a151=a154.screen.ROOT,
               a152=a152.ROOT, a153=a154.transfer.ROOT, a154=a154.ROOT)
CELLS = tuple((host, task) for host in ('dps', 'pigdm') for task in a152.TASKS)
ARMS = ('SCALAR', 'K1')
METRICS = a154.METRICS
BUDGET = {'dps': (1000, 100), 'pigdm': (100, 10)}
COSTS = (*panel.COSTS, 'optimizer_backward_completed', 'base_H_actions', 'base_adjoint_actions',
         'module_H_actions', 'module_adjoint_actions', 'corrections')


def cell_name(host, task):
    return f'{host}_{task}'


def config_gate(host, task, expected, recorded):
    """Check the native A152 and A154 archive layouts against regenerated plans."""
    if host == 'dps':
        old, current = dict(recorded), dict(expected)
        for config in (old, current):
            code = config.pop('code_sha256')
            names = {Path(path).name: sha for path, sha in code.items()}
            files.require(len(names) == len(code), 'Ambiguous A152 code manifest')
            config['code_sha256'] = names
        files.require(old == current and old['candidate'] == 'K4' and old['caps'] == a152.DEPTHS and
                      old['solver_rtol'] == panel.temporal.late.depth.GRAD_RTOL, 'A152 frozen DPS K4 plan differs')
    else:
        files.require((recorded['experiment'], recorded['mode'], recorded['host'], recorded['task']) ==
                      ('A154', 'holdout', host, task) and recorded['settings'] == expected and
                      recorded['input_sha256'] == expected['source_sha256'], 'A154 frozen PiGDM plan differs')
        evidence.qualify_parent_code(recorded, task, {})
    grid, positions, _ = panel.schedule(host)
    cases = expected['cases']
    files.require((expected['host'], expected['task']) == (host, task) and expected['grid'] == grid and
                  tuple(expected['positions']) == positions and (len(grid), len(positions)) == BUDGET[host] and
                  tuple(row['image_id'] for row in cases) == a152.IDS and
                  len({row['image_sha256'] for row in cases}) == len(a152.IDS),
                  'A158 host, native budget, or confirmation panel differs')
    for row in cases:
        image_id = row['image_id']
        index = int(image_id)
        files.require(row['task'] == task and row['key'] == f'{task}_{image_id}_n050_s{1000+index}' and
                      Path(row['image']).name == f'{image_id}.png' and evidence.validate_sha(row['image_sha256']) and
                      (row['sigma'], row['seed'], row['measurement_seed'], row['kernel_seed'], row['mask_seed']) ==
                      (.05, 1000+index, (1000 if host == 'dps' else 2000)+index, 3000+index, 2001000+index),
                      f'{host}/{task}/{image_id}: frozen task, image signature or seeds differ')
    files.require(evidence.validate_sha(expected['checkpoint']['sha256']) and
                  (expected['kernel'] is None) == (task == 'gaussian_deblur'), 'Frozen checkpoint or kernel differs')


def observation_record(folder, case, summary_case, cfg):
    row, record = evidence.read_source(folder / 'run.json')
    path = folder / 'observation.pt'
    ref = evidence.ref(path)
    cost = row['actual_cost'] if cfg['host'] == 'dps' else row['cost']
    expected = len(cfg['grid']) * len(cfg['arms'])
    files.require(row == summary_case and row['status'] == 'complete' and row['case'] == case and
                  set(row['arms']) == set(cfg['arms']) and
                  cost['forward_attempts'] == cost['forwards'] == cost['input_vjp_attempts'] == expected and
                  cost['optimizer_backward_attempts'] == cost['input_jvp_attempts'] == 0 and
                  ref['sha256'] == row['artifacts']['observation.pt'],
                  f'{cfg["host"]}/{case["key"]}: archived run, budget or observation SHA-256 differs')
    return dict(file=ref, run=record)


def preflight_cell(host, task, sources, images, destination):
    import numpy as np
    from PIL import Image

    if host == 'dps':
        folder = sources['a152'] / task
        prepare = a152.prepare(task, images, *(sources[name].resolve() for name in ('a102', 'a149', 'a151')))
    else:
        folder = sources['a154'] / f'holdout_pigdm_{task}'
        prepare = a154.holdout_inputs(host, task, images, sources['a102'], sources['a149'], sources['a153'])
    recorded, plan_ref = evidence.read_source(folder / 'resolved_config.json')
    config_gate(host, task, prepare, recorded)
    summary, summary_ref = evidence.read_source(folder / 'summary.json')
    cases = prepare['cases']
    files.require(summary['status'] == 'complete' and summary['task'] == task and
                  summary['experiment'] == ('A152' if host == 'dps' else 'A154') and
                  (host == 'dps' or (summary['mode'], summary['host']) == ('holdout', host)) and
                  [row['case'] for row in summary['cases']] == cases and summary['group']['images'] == len(cases),
                  'Frozen parent summary differs')
    kernel = None
    if prepare['kernel'] is not None:
        # The native plan preparer already authenticated this file against the producing manifest.
        kernel = np.load(prepare['kernel'], allow_pickle=False)
        files.require(kernel.shape == (61, 61) and np.issubdtype(kernel.dtype, np.floating) and
                      np.isfinite(kernel).all(), 'Frozen motion kernel layout differs')
    observations = {}
    for case, summary_case in zip(cases, summary['cases']):
        with Image.open(case['image']) as image:
            files.require(image.format == 'PNG' and image.size == (256, 256), 'Frozen FFHQ image layout differs')
        key = case['key']
        obs = observation_record(folder / 'cases' / key, case, summary_case, prepare)
        copy = destination / 'cases' / key / 'observation.pt'
        copy.parent.mkdir(parents=True)
        shutil.copyfile(obs['file']['path'], copy)
        obs['copy'] = evidence.ref(copy)
        files.require(obs['copy']['sha256'] == obs['file']['sha256'], 'Observation changed during copy')
        obs['tensor'] = target.tensor_id(evidence.load_observation(copy))
        observations[key] = obs
    return prepare, kernel, dict(plan=plan_ref, summary=summary_ref, observations=observations)


def arm_sampler(runtime, host, active, arm, refine, select):
    """Bind the selector in the actual sampler's globals, including its nested callbacks."""
    files.require(runtime.policy is target.runtime.scalar_rule, 'Native scalar policy changed')
    run = (panel.native_instrument(runtime, host, active, (), None, refine)
           if arm == 'K1' else runtime.run)
    bindings = dict(run.__globals__, policy=SimpleNamespace(select=select))
    bound = FunctionType(run.__code__, bindings, run.__name__, run.__defaults__, run.__closure__)
    bound.__kwdefaults__ = run.__kwdefaults__
    return bound


def run_native(cfg, case, arm, model, wave, y, op, counts, progress=None, **sample_kwargs):
    host, active = cfg['host'], tuple(cfg['positions'])
    selected, physical = [], []
    solve = a154.screen.depth_function(1) if arm == 'K1' else None
    view = panel.parent.ObservedResponse(op) if solve is not None else None

    def select(dot, r2, d2, size, sigma):
        row = target.select_target('one', dot, r2, d2, size, sigma)
        selected.append(dict(omega=row['weight'], gamma=row['gamma'], resolved=row['resolved'],
                             sigma=sigma, residual_energy=r2, response_energy=d2, residual_response_dot=dot))
        return row

    def refine(q, residual, alpha, scalar, t, _clean):
        files.require(scalar['weight'] == 1. and scalar['gamma'] == selected[-1]['gamma'],
                      'Physical K1 did not receive the unshrunk target')
        entry = dict(t=t, q=q, residual=residual, alpha=alpha, scalar=scalar)
        _, delta, trace = solve(wave, view, entry, counts)
        physical.append(dict(t=t, omega=scalar['weight'], gamma=scalar['gamma'], **trace))
        return delta

    runtime = history.native({'case': case}, host)
    run = arm_sampler(runtime, host, active, arm, refine, select)
    if host == 'pigdm':
        output, detail = run('A158', model, op, y, case, 'SHRINK', counts, progress=progress, **sample_kwargs)
    else:
        output, detail = run(model, op, y, case, 'SHRINK', cfg['diffusion_config'], cfg['dps_root'],
                             counts, progress=progress, **sample_kwargs)
    grid = cfg['grid']
    panel.count_budget(counts, len(grid), 0, len(grid), grid)
    trace = detail['trace']
    files.require(detail['grid'] == grid and [row['t'] for row in trace] == grid and len(selected) == len(grid) and
                  tuple(row['t'] for row in physical) == (active if arm == 'K1' else ()) and
                  all(row['updates'] in (0, 1) for row in physical), 'A158 native or K1 coverage differs')
    for row, audit in zip(trace, selected):
        files.require(row['weight'] == audit['omega'] == 1. and row['gamma'] == audit['gamma'] and
                      row['reason'] == 'A117_ONLINE_WITHOUT_SHRINK' and audit['sigma'] == case['sigma'],
                      'Native trace did not consume the A156 unshrunk selector')
        row.update(audit)
    return output, detail, physical


def measure(folder, cfg, case, arm, model, wave, kernel, gpu, truth, record, persist):
    import torch

    started = time.perf_counter()
    grid, active = cfg['grid'], cfg['positions']
    entry = []

    def progress(step, _count):
        interval = 250 if cfg['host'] == 'dps' else 50
        if step % interval == 0:
            print(f'A158 PROGRESS {cfg["host"]} {case["key"]} {arm} {step}/{len(grid)} '
                  f'elapsed={time.perf_counter()-started:.1f}s', flush=True)

    with clock.counters(model.model) as counts:
        native.initialize_counts(counts)

        def at_entry(_network, args):
            if counts['forwards'] == len(grid) - len(active):
                entry.append(target.tensor_id(args[0]))

        def reconstruct():
            y, op = parent.checked_observation(folder, cfg, case, model.device, kernel, counts)
            return run_native(cfg, case, arm, model, wave, y, op, counts, progress)

        try:
            with model.model.register_forward_pre_hook(at_entry), a152.gpu_samples(gpu) as samples:
                (output, detail, physical), seconds = clock.clocks(torch.cuda.synchronize, reconstruct)
            files.require(len(entry) == 1 and bool(torch.isfinite(output).all()), 'A158 late entry or output differs')
            pairing = history.fingerprint(detail, shared.rng(), counts, cfg['host'])
            status = a152.timing_status(samples)
            trace = folder / f'{arm}_trace.json'
            files.write(trace, dict(selection=detail['trace'], physical=physical))
            record.update(a154.scored(output, truth, seconds, status, cfg['host'], physical),
                          status='complete', late_entry=entry[0], pairing=pairing, gpu_samples=samples,
                          trace=evidence.ref(trace))
        except BaseException as error:
            record.update(status='failed', error=repr(error))
            raise
        finally:
            record['counts'] = {key: counts.get(key, 0) for key in COSTS}
            persist()


def run_case(root, cfg, case, model, wave, kernel, gpu, index, observation):
    from modules.main_single import load_image_as_tensor

    folder = root / 'cases' / case['key']
    files.require(files.digest(folder / 'observation.pt') == observation['copy']['sha256'],
                  'A158 paired observation changed after preflight')
    files.require(files.digest(case['image']) == case['image_sha256'], 'Frozen image changed after preflight')
    truth = (load_image_as_tensor if cfg['host'] == 'dps' else shared.load_image)(case['image'])
    row = dict(case=case, observation=observation, status='running', arms={})

    def persist():
        files.write(folder / 'run.json', row)

    try:
        for arm in ARMS[::1 if index % 2 == 0 else -1]:
            record = row['arms'][arm] = dict(status='running')
            persist()
            measure(folder, cfg, case, arm, model, wave, kernel, gpu, truth, record, persist)
            print('A158 COMPLETE', cfg['host'], case['key'], arm, record['quality'],
                  f'{record["full_seconds"]:.2f}s', record['timing_status'], flush=True)
        left, right = (row['arms'][arm] for arm in ARMS)
        files.require(left['pairing'] == right['pairing'] and left['late_entry'] == right['late_entry'],
                      'A158 pair did not share initial/final RNG, grid and late entry')
        row['status'] = 'complete'
    except BaseException as error:
        row.update(status='failed', error=repr(error))
        raise
    finally:
        persist()
    return row


def paired_row(host, task, case):
    result = dict(host=host, task=task, image_id=case['case']['image_id'])
    for arm in ARMS:
        row = case['arms'][arm]
        metrics = evidence.metric_values(row)
        seconds = row['full_seconds']
        files.require(math.isfinite(seconds) and seconds > 0, 'Invalid reconstruction wall clock')
        result.update({f'{arm}_{metric}': metrics[metric] for metric in METRICS},
                      **{f'{arm}_seconds': seconds, f'{arm}_timing_status': row['timing_status'],
                         f'{arm}_updates': row['physical_updates']})
    for metric in METRICS:
        result[f'delta_{metric}'] = result[f'K1_{metric}'] - result[f'SCALAR_{metric}']
    result['k1_over_scalar'] = result['K1_seconds'] / result['SCALAR_seconds']
    return result


def summarize(rows):
    effects = {}
    for metric in METRICS:
        key, sign = f'delta_{metric}', -1 if metric == 'lpips' else 1
        values = [row[key] for row in rows]
        worst = min(rows, key=lambda row: sign * row[key])
        wins = sum(sign * value > 0 for value in values)
        effects[metric] = dict(mean=statistics.mean(values), wins=wins, win_rate=wins / len(rows),
                               ties=values.count(0), worst_id=worst['image_id'], worst=worst[key])
    stable = [row['k1_over_scalar'] for row in rows if
              all(row[f'{arm}_timing_status'] == 'no_other_pid_sampled' for arm in ARMS)]
    arms = {arm: dict(seconds_mean=statistics.mean(row[f'{arm}_seconds'] for row in rows),
                      timing=dict(Counter(row[f'{arm}_timing_status'] for row in rows)),
                      physical_updates=sum(row[f'{arm}_updates'] for row in rows)) for arm in ARMS}
    return dict(images=len(rows), effects=effects, arms=arms,
                clock=dict(median=statistics.median(row['k1_over_scalar'] for row in rows),
                           no_other_pid_pairs=len(stable), no_other_pid_median=statistics.median(stable) if stable else None))


def write_summary(root, report, rows):
    files.write(root / 'summary.json', report)
    if rows:
        with (root / 'paired_per_image.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [f'A158 {report["status"]} | stage={report["stage"]}',
             f'commit={report.get("commit")} base={BASE} root={root}',
             f'gpu={report["gpu"]} wall={report["wall_seconds"]:.1f}s log={root / "run.log"}',
             'FFHQ 00020–00029, sigma=.05, D=K1-SCALAR; omega=1 both arms',
             'DPS: A152 K4 configuration, 1000 F/1000 VJP per arm; PiGDM: A154, 100 F/100 VJP per arm',
             f'complete pairs={len(rows)}/40; complete-pair F and VJP each={report["paired_cost"]}',
             'Planned 44000 F / 44000 VJP / 0 optimizer B / 0 input JVP']
    if report.get('error'):
        lines.append(f'failure: {report["error"]}')
    for name, cell in report['cells'].items():
        lines.append(f'{name}: {cell["status"]} | {cell["completed_pairs"]}/10 pairs')
        if 'group' not in cell:
            continue
        group = cell['group']
        for metric, effect in group['effects'].items():
            lines.append(f'  {metric.upper()} {effect["mean"]:+.6f}, wins={effect["wins"]}/{group["images"]}, '
                         f'ties={effect["ties"]}, worst={effect["worst_id"]} ({effect["worst"]:+.6f})')
        timing = group['clock']
        lines.append(f'  median K1/SCALAR {timing["median"]:.3f}x; no other PID sampled '
                     f'{timing["no_other_pid_pairs"]}/{group["images"]}, median={timing["no_other_pid_median"]}')
        for arm, stats in group['arms'].items():
            lines.append(f'  {arm} mean {stats["seconds_mean"]:.2f}s; GPU {stats["timing"]}; '
                         f'physical updates {stats["physical_updates"]}')
    (root / 'SUMMARY.txt').write_text('\n'.join(lines) + '\n')


def execute(root, sources, images, gpu):
    import torch
    from modules.diffusion_model import FFHQDiffusionModel
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    started = time.perf_counter()
    report = dict(experiment='A158', status='running', stage='frozen input preflight', gpu=gpu, paired_cost=0,
                  cells={cell_name(*cell): dict(status='pending', completed_pairs=0) for cell in CELLS})
    rows, configs = [], {}
    try:
        report['commit'] = evidence.git('rev-parse', 'HEAD')
        files.require(evidence.git('rev-parse', 'HEAD^') == BASE and
                      not evidence.git('status', '--porcelain', '--untracked-files=no'),
                      'Run A158 from its clean locked checkout based directly on A156')
        for host, task in CELLS:
            name = cell_name(host, task)
            report['cells'][name]['status'] = 'preflight'
            config, kernel, references = preflight_cell(host, task, sources, images, root / name)
            # The parent preparer verifies the A75/A88 vendored source manifest
            # against this checkout. Execute the verified copy in the worktree.
            runtime_config = (dict(config, dps_root=str(evidence.PROJECTS.parent / 'DPS'))
                              if host == 'dps' else config)
            configs[name] = runtime_config, kernel, references
            files.write(root / name / 'resolved_config.json',
                        dict(parent_settings=config, archive=references, arms=ARMS, omega=1., physical_cap=1,
                             runtime_dps_root=runtime_config.get('dps_root'), precision='LEGACY_IEEE'))
            report['cells'][name]['status'] = 'ready'
        checkpoint = config['checkpoint']
        images_sha = [case['image_sha256'] for case in config['cases']]
        files.require(all(cfg['checkpoint'] == checkpoint and [c['image_sha256'] for c in cfg['cases']] == images_sha
                          for cfg, _, _ in configs.values()), 'A158 cells do not share the frozen FFHQ panel')
        report['stage'] = 'software and resource preflight'
        software, source_refs = evidence.software_environment(torch)
        report['resources'] = panel.admission.check(torch, root)
        with precision('LEGACY_IEEE') as policy:
            device = evidence.device_environment(torch, gpu, policy)
            files.require(device['default_dtype'] == 'torch.float32', 'A158 requires native float32')
            files.write(root / 'environment.json', dict(commit=report['commit'], software=software,
                                                        software_sources=source_refs, device=device))
            report['stage'] = 'model load'
            model = FFHQDiffusionModel(checkpoint['path'], device='cuda:0')
            files.require(all(param.dtype == torch.float32 for param in model.model.parameters()),
                          'Frozen FFHQ model dtype differs')
            wave = OrthogonalDWT2D(wave='db4', level=3).to(model.device)
            with frozen_network(model.model), input_vjp_parameters(model.model), native.dps_reference_scope():
                for host, task in CELLS:
                    name = report['stage'] = cell_name(host, task)
                    cell = report['cells'][name]
                    cell['status'] = 'running'
                    config, kernel, references = configs[name]
                    cell_rows = []
                    for index, case in enumerate(config['cases']):
                        row = run_case(root / name, config, case, model, wave, kernel, gpu, index,
                                       references['observations'][case['key']])
                        pair = paired_row(host, task, row)
                        rows.append(pair)
                        cell_rows.append(pair)
                        cell['completed_pairs'] += 1
                        report['paired_cost'] += sum(row['arms'][arm]['counts']['forwards'] for arm in ARMS)
                    cell.update(status='complete', group=summarize(cell_rows))
                    report['wall_seconds'] = time.perf_counter() - started
                    write_summary(root, report, rows)
        files.require(len(rows) == 40 and report['paired_cost'] == 44000, 'A158 full batch budget differs')
        report.update(status='complete', stage='complete')
    except BaseException as error:
        cell = report['cells'].get(report['stage'])
        if cell is not None:
            cell['status'] = 'failed'
        report.update(status='failed', error=repr(error))
        raise
    finally:
        report['wall_seconds'] = time.perf_counter() - started
        write_summary(root, report, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--images', type=Path, default=IMAGES)
    parser.add_argument('--gpu', type=int, required=True)
    for name, path in SOURCES.items():
        parser.add_argument(f'--{name}', type=Path, default=path)
    args = parser.parse_args()
    root, images = args.root.resolve(), args.images.resolve()
    sources = {name: getattr(args, name).absolute() for name in SOURCES}
    for path in (images, evidence.PROJECTS.parent, *sources.values(), *SOURCES.values()):
        path = path.resolve()
        if root.is_relative_to(path) or path.is_relative_to(root):
            parser.error(f'A158 output overlaps frozen input {path}')
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / '.a158.lock'):
        if any(path.name not in ('run.log', '.a158.lock') for path in root.iterdir()):
            parser.error('A158 needs a fresh run directory')
        execute(root, sources, images, args.gpu)


if __name__ == '__main__':
    main()
