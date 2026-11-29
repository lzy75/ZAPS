"""Screen existing physical depth and temporal windows on frozen A149/A150 pairs."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import statistics
from types import FunctionType
from unittest.mock import patch

from utils import diag_a150_guarded_temporal_confirmation as temporal
from utils.a54_session import exclusive

parent, panel, rules = temporal.parent, temporal.panel, temporal.rules
files, clock, native, zaps = temporal.files, temporal.clock, temporal.native, temporal.zaps
history, shared, bridge = temporal.history, temporal.shared, temporal.bridge
ROOT = temporal.ROOT.with_name('diag_a151_existing_settings_screen')
SETS = {
    ('dps', 'gaussian_deblur'): ('physical_depth', False, (4, 8)),
    ('dps', 'motion_deblur'): ('physical_depth', False, (4, 8)),
    ('dps', 'super_resolution'): ('physical_depth', True, (4, 8)),
    ('pigdm', 'inpainting'): ('physical_depth', True, (4, 8)),
    ('zaps', 'super_resolution'): ('temporal_positions', True, (3, 4)),
}
DIAGNOSTIC = ('pigdm', 'super_resolution')
METRICS = parent.METRICS


def inputs(host, task, a149, a150):
    suffix = f'{host}_{task}'
    cfg, frozen, hashes, grid, active, warm = temporal.parent_records(host, task, a149/suffix)
    source = a150/suffix
    plan, summary = source/'resolved_config.json', source/'summary.json'
    p, s = files.read(plan), files.read(summary)
    files.require(p['experiment'] == s['experiment'] == 'A150' and p['host'] == s['host'] == host and
                  p['task'] == s['task'] == task and s['status'] == 'complete' and
                  s['completed_cases'] == len(parent.IDS) and p['strength'] == 1. and
                  p['active'] == list(active) and p['warm'] == list(warm) and p['input_sha256'] == hashes,
                  'A151 requires the same complete A150 panel')
    for path, expected in p['code_sha256'].items():
        files.require(files.digest(path) == expected, f'A150 source changed: {path}')
    records = {r['case']['key']: r for r in s['cases']}
    source_files = dict(hashes, **{str(plan): files.digest(plan), str(summary): files.digest(summary)})
    cases = []
    for folder, physical in frozen:
        case = physical['case']
        run = source/'cases'/case['key']/'run.json'
        record = files.read(run)
        files.require(record == records[case['key']] and record['status'] == 'complete' and
                      record['case'] == case and record['source_run_sha256'] == hashes[str(folder/'run.json')] and
                      all(record['arms'][a] == physical['arms'][a] for a in parent.ARMS),
                      f'A150 case/control pairing differs: {case["key"]}')
        method, reference = record['arms'][temporal.ARM], physical['arms']['DIAGONAL']
        files.require(all(method[key] == reference[key] for key in
                          ('method_nfe', 'input_vjp', 'optimizer_backward')), 'A150 reference budget differs')
        source_files[str(run)] = files.digest(run)
        cases.append((folder, physical, run.parent, record))
    return cfg, cases, source_files, grid, active, warm


def depth_function(updates):
    # Bind a separate global namespace so the historical solve is unchanged and
    # the temporal CG still sees its original iteration cap and tolerance.
    depth = panel.temporal.late.depth
    original = depth.solve_depth
    namespace = dict(original.__globals__, MAX_UPDATES=updates)
    return FunctionType(original.__code__, namespace, original.__name__)


def check_timing_counts(counts, grid, host):
    panel.count_budget(counts, len(grid), int(host == 'zaps'), 0 if host == 'zaps' else len(grid), grid)


def native_sample(cfg, case, source, model, wave, kernel, depth, use_temporal, schedule, reference):
    import torch
    from utils.diag_pigdm_noisy_r1 import fingerprint

    host, device = cfg['host'], model.device
    grid, active, warm = schedule
    physical, trace, entry = [], [], []
    solve = depth_function(depth)
    with clock.counters(model.model) as counts:
        native.initialize_counts(counts)
        counts.update(graph_builds=0, graph_actions=0)

        def at_entry(_network, args):
            if len(counts['calls']) == len(grid)-len(active)+1:
                entry.append(fingerprint(args[0]))

        def sample():
            y, op = parent.checked_observation(source, cfg, case, device, kernel, counts)
            view = panel.parent.ObservedResponse(op)
            remember, refine = None, None
            if use_temporal:
                geom = panel.method.Geometry(case['task'], op, torch.zeros((1,3,256,256),device=device), counts)
                remember, refine = rules.controller(geom, wave, 'GUARDED', case['sigma'], counts, trace)

            def update(q, residual, alpha, scalar, t, clean):
                row = dict(t=t, q=q, residual=residual, alpha=alpha, scalar=scalar)
                _, delta, details = solve(wave, view, row, counts)
                physical.append(dict(t=t, **details))
                if refine is not None:
                    return refine(q, residual, alpha, scalar, t, clean, delta)
                return delta

            rt = history.native({'case': case}, host)
            run = panel.native_instrument(rt, host, active, warm if use_temporal else (), remember, update)
            if host == 'pigdm':
                return run('A151', model, op, y, case, 'SHRINK', counts)
            return run(model, op, y, case, 'SHRINK', cfg['diffusion_config'], cfg['dps_root'], counts)

        with model.model.register_forward_pre_hook(at_entry):
            (out, detail), seconds = clock.clocks(torch.cuda.synchronize, sample)
        pairing = history.fingerprint(detail, shared.rng(), counts, host)
    check_timing_counts(counts, grid, host)
    files.require(entry == [reference['late_entry']] and pairing == reference['pairing'] and
                  detail['grid'] == grid and [p['t'] for p in detail['trace'] if 'weight' in p] == grid and
                  tuple(row['t'] for row in physical) == active and
                  tuple(row['t'] for row in trace) == (active if use_temporal else ()) and
                  all(row['updates'] <= depth for row in physical), 'A151 native pairing or schedule differs')
    return out, seconds, counts, physical, trace


def zaps_samples(cfg, case, source, model, wave, kernel, schedule, windows):
    import torch

    grid, active, _ = schedule
    device = model.device
    with clock.counters(model.model) as prefix_counts:
        def train():
            y, op = parent.checked_observation(source, cfg, case, device, kernel, prefix_counts)
            return zaps.train_prefix(model, op, y, case)
        prefix, prefix_seconds = clock.clocks(torch.cuda.synchronize, train)
    panel.count_budget(prefix_counts, 270, 9, 0, grid*9)
    result, phases, rng = {}, dict(prefix=prefix_counts), None
    for window in (None, *windows):
        trace = []
        current = () if window is None else active[-window:]
        with clock.counters(model.model) as counts:
            native.initialize_counts(counts)
            counts.update(graph_builds=0, graph_actions=0)

            def sample():
                y, op = parent.checked_observation(source, cfg, case, device, kernel, counts)
                context = nullcontext()
                if window is not None:
                    geom = panel.method.Geometry(case['task'], op, torch.zeros((1,3,256,256),device=device), counts)
                    warm = panel.temporal.buffer_positions(grid, current)
                    hook = temporal.zaps_hook(geom, wave, case['sigma'], current, warm, counts, trace)
                    context = patch.object(zaps, '_custom_suffix', hook)
                with context:
                    return zaps.run_suffix(model, op, y, case, parent.ZAPS_SUFFIXES['DIAGONAL'], prefix)

            (out, detail), seconds = clock.clocks(torch.cuda.synchronize, sample)
        check_timing_counts(counts, grid, 'zaps')
        files.require([p['t'] for p in detail['trace']] == grid and tuple(r['t'] for r in trace) == current,
                      'A151 ZAPS coverage differs')
        for key, value in detail['module_counts'].items():
            if key in counts:
                counts[key] += value
        phase = 'physical_replay' if window is None else f'W{window}'
        phases[phase] = counts
        if window is None:
            rng, replay = detail['final_rng'], out
        else:
            files.require(parent.rng_equal(rng, detail['final_rng']), 'A151 ZAPS final RNG differs')
            result[phase] = (out, prefix_seconds+seconds, counts, [], trace)
    return result, phases, replay


def measure(destination, cfg, source, original, old, model, wave, kernel, schedule, index):
    import torch
    from modules.main_single import load_image_as_tensor

    host, task, case = cfg['host'], cfg['task'], original['case']
    _, use_temporal, settings = SETS[host, task]
    reference = original['arms']['DIAGONAL']
    if index % 2:
        settings = settings[::-1]
    truth = (shared.load_image if host == 'pigdm' else load_image_as_tensor)(case['image'])
    replay_error = None
    if host == 'zaps':
        result, phases, replay = zaps_samples(cfg, case, source, model, wave, kernel, schedule, settings)
        metric = bridge.output_metrics(replay, truth)
        replay_error = {k: abs(metric['quality'][k]-reference['quality'][k]) for k in METRICS}
        replay_error['raw_mse'] = abs(metric['raw_mse']-reference['raw_mse'])
        tolerance = dict(psnr=.002, ssim=.0002, lpips=.0002, raw_mse=2e-6)
        files.require(all(replay_error[k] <= tol for k, tol in tolerance.items()),
                      f'A151 ZAPS replay differs: {replay_error}')
    else:
        result = {f'K{k}': native_sample(cfg, case, source, model, wave, kernel, k, use_temporal,
                                          schedule, reference) for k in settings}
        phases = {name: value[2] for name, value in result.items()}
    arms = dict(old['arms'])
    artifacts = {}
    for name, (out, seconds, counts, physical, trace) in result.items():
        files.require(bool(torch.isfinite(out).all()), 'Nonfinite reconstruction')
        row = dict(**bridge.output_metrics(out, truth), full_seconds=seconds,
                   method_nfe=reference['method_nfe'], input_vjp=reference['input_vjp'],
                   optimizer_backward=reference['optimizer_backward'],
                   physical_updates=sum(p['updates'] for p in physical),
                   mean_beta=statistics.mean(r['beta'] for r in trace) if trace else None,
                   timing_source='A151')
        logfile = destination/f'{name}_trace.json'
        files.write(logfile, dict(physical=physical, temporal=trace))
        artifacts[logfile.name] = files.digest(logfile)
        arms[name] = row
        print('A151 COMPLETE', host, case['key'], name, row['quality'], flush=True)
    actual = {k: sum(p.get(k, 0) for p in phases.values()) for k in panel.COSTS}
    return dict(status='complete', case=case, arms=arms, actual_cost=actual, phases=phases,
                replay_error=replay_error, artifacts=artifacts)


def paired(cases, candidate, reference):
    row = bridge.paired(cases, candidate, reference)
    d = row['delta']
    row['passes'] = len(cases) == len(parent.IDS) and row['psnr_wins'] >= 7 and         d['psnr'] >= .10 and d['ssim'] >= 0 and d['lpips'] <= 0
    return row


def group(cases, host, task):
    factor, use_temporal, settings = SETS[host, task]
    reference = 'TEMPORAL' if use_temporal else 'DIAGONAL'
    candidates = tuple(f'{"W" if host == "zaps" else "K"}{n}' for n in settings)
    arms = {}
    for name in ('BASE', 'SCALAR', 'DIAGONAL', 'TEMPORAL', *candidates):
        rows = [entry['arms'][name] for entry in cases]
        arms[name] = dict(
            quality={k: statistics.mean(row['quality'][k] for row in rows) for k in METRICS},
            seconds=statistics.mean(row['full_seconds'] for row in rows),
            nfe=rows[0]['method_nfe'], input_vjp=rows[0]['input_vjp'],
            timing_source='A151' if name in candidates else 'A150' if name == 'TEMPORAL' else 'A149')
        if name in candidates:
            betas = [row['mean_beta'] for row in rows if row['mean_beta'] is not None]
            arms[name]['mean_physical_updates'] = statistics.mean(row['physical_updates'] for row in rows) \
                if host != 'zaps' else None
            arms[name]['mean_beta'] = statistics.mean(betas) if betas else None
    results = [paired(cases, c, r) for c in candidates for r in ('SCALAR', reference)]
    return dict(images=len(cases), factor=factor, frozen_reference=reference, arms=arms,
                paired=results, qualified=[p['candidate'] for p in results if p['reference'] == 'SCALAR' and p['passes']])


def execute(host, task, root, a149, a150):
    import numpy as np
    import torch
    from modules.main_single import load_diffusion_model
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    cfg, cases, frozen, grid, active, warm = inputs(host, task, a149, a150)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root/'worker.lock'):
        path, settings = root/'summary.json', root/'resolved_config.json'
        factor, use_temporal, values = SETS[host, task]
        config = dict(experiment='A151', host=host, task=task, factor=factor, settings=list(values),
                      use_temporal=use_temporal, input_sha256=frozen, code_sha256=files.digest(__file__),
                      solver_rtol=panel.temporal.late.depth.GRAD_RTOL, temporal_strength=1.)
        if settings.is_file():
            files.require(files.read(settings) == config, 'A151 frozen settings differ')
        else:
            files.write(settings, config)
        if path.is_file() and files.read(path)['status'] == 'complete':
            print('A151 SUMMARY', host, task, files.read(path)['group'], flush=True)
            return
        report = dict(status='running', experiment='A151', host=host, task=task, cases=[],
                      actual_cost=dict.fromkeys(panel.COSTS, 0), cost_is_lower_bound=False)
        files.write(path, report)
        try:
            report['resource'] = panel.admission.check(torch, root)
            model = load_diffusion_model('ffhq', 'cuda:0')
            model.model.load_state_dict(torch.load(cfg['checkpoint']['path'],map_location='cpu',
                                                   weights_only=True), strict=True)
            model.model.eval()
            wave = OrthogonalDWT2D(wave='db4',level=3).to(model.device)
            kernel = None if cfg['kernel'] is None else np.load(cfg['kernel'], allow_pickle=False)
            scope = native.dps_reference_scope() if host == 'dps' else nullcontext()
            derivative = input_vjp_parameters(model.model) if host != 'zaps' else nullcontext()
            with precision('LEGACY_IEEE'), frozen_network(model.model), derivative, scope:
                for index, (source, original, _, old) in enumerate(cases):
                    folder = root/'cases'/original['case']['key']
                    record = folder/'run.json'
                    if record.is_file():
                        row = files.read(record)
                        files.require(row['status'] == 'complete' and row['case'] == original['case'] and
                                      all(files.digest(folder/name) == sha for name, sha in row['artifacts'].items()),
                                      f'Incomplete or changed A151 case at {folder}')
                    else:
                        folder.mkdir(parents=True)
                        files.write(record, dict(status='running', case=original['case']))
                        row = measure(folder, cfg, source, original, old, model, wave, kernel,
                                      (grid, active, warm), index)
                        files.write(record, row)
                    report['cases'].append(row)
                    for key, count in row['actual_cost'].items():
                        report['actual_cost'][key] += count
                    files.write(path, report)
            expected = len(cases)*(360 if host == 'zaps' else 2*len(grid))
            files.require(report['actual_cost']['forwards'] == expected, 'A151 total NFE differs')
            report.update(status='complete', group=group(report['cases'], host, task))
        except BaseException as exc:
            report.update(status='failed', error=repr(exc), cost_is_lower_bound=True)
            raise
        finally:
            files.write(path, report)
    print('A151 SUMMARY', host, task, report['group'], flush=True)


def audit_pigdm(root, a149, a150):
    _, cases, frozen, _, active, _ = inputs(*DIAGNOSTIC, a149, a150)
    rows = []
    for _, original, source, record in cases:
        path = source/'trace.json'
        sha = files.digest(path)
        files.require(sha == record['artifacts']['trace.json'], 'A150 ΠGDM SR trace changed')
        frozen[str(path)] = sha
        trace = files.read(path)
        files.require(tuple(p['t'] for p in trace) == active, 'Archived trace grid differs')
        nonzero = [p for p in trace if p['proposal_energy'] > 0]
        rows.append(dict(case=original['case']['key'], points=len(trace), no_proposal=len(trace)-len(nonzero),
                         constrained=sum(rules.maximum_fraction(p['slope'],p['curvature'],p['tolerance']) < 1
                                         for p in nonzero), numerical_backtracks=sum(p['halvings'] for p in nonzero),
                         mean_beta=statistics.mean(p['beta'] for p in trace),
                         median_proposal_energy=statistics.median(p['proposal_energy'] for p in trace),
                         median_response_energy_per_proposal_energy=statistics.median(
                             p['curvature']/p['proposal_energy'] for p in nonzero) if nonzero else None))
    report = dict(status='complete', host=DIAGNOSTIC[0], task=DIAGNOSTIC[1], cases=rows,
                  points=sum(r['points'] for r in rows), no_proposal=sum(r['no_proposal'] for r in rows),
                  constrained=sum(r['constrained'] for r in rows),
                  numerical_backtracks=sum(r['numerical_backtracks'] for r in rows),
                  mean_beta=statistics.mean(r['mean_beta'] for r in rows), new_nfe=0, inputs=frozen)
    files.write(root/'pigdm_super_resolution_audit.json', report)
    print('A151 SR AUDIT', {k: v for k, v in report.items() if k not in ('inputs','cases')}, flush=True)


def matrix(root):
    rows = []
    for host, task in SETS:
        path = root/f'{host}_{task}'/'summary.json'
        report = files.read(path) if path.is_file() else dict(status='missing')
        row = dict(host=host, task=task, status=report['status'], completed_cases=len(report.get('cases', [])))
        if row['status'] == 'complete':
            row.update(report['group'], actual_cost=report['actual_cost'])
        if report.get('error'):
            row['error'] = report['error']
        rows.append(row)
        print('A151 MATRIX', row, flush=True)
    done = sum(row['status'] == 'complete' for row in rows)
    audit = root/'pigdm_super_resolution_audit.json'
    report = dict(cells=rows, completed_cells=done, planned_cells=len(SETS), sr_audit_ready=audit.is_file())
    files.write(root/'matrix.json', report)
    print('A151 REPORT', root/'matrix.json', f'{done}/{len(SETS)}', 'SR audit:', audit.is_file(), flush=True)
    return done == len(SETS) and audit.is_file()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', choices=('dps','pigdm','zaps','audit','matrix'))
    parser.add_argument('task', choices=panel.TASKS, nargs='?')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--a149', type=Path, default=parent.ROOT)
    parser.add_argument('--a150', type=Path, default=temporal.ROOT)
    args = parser.parse_args()
    root, a149, a150 = args.root.resolve(), args.a149.resolve(), args.a150.resolve()
    if any(root.is_relative_to(source) or source.is_relative_to(root) for source in (a149, a150)):
        parser.error('A151 and parent output roots must be separate')
    if args.host == 'matrix':
        raise SystemExit(0 if matrix(root) else 1)
    if args.host == 'audit':
        audit_pigdm(root, a149, a150)
        return
    if (args.host, args.task) not in SETS:
        parser.error('unregistered A151 combination')
    execute(args.host, args.task, root/f'{args.host}_{args.task}', a149, a150)


if __name__ == '__main__':
    main()
