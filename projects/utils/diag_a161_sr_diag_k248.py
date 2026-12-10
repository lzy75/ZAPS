"""A161d paired ImageNet SR plumbing and depth comparison report."""
from collections import Counter
import csv
from itertools import combinations
import math
from pathlib import Path
from statistics import mean, median

from utils import diag_a161_scalar_anchor as paired_runner
from utils import a161_anchor_runtime as runtime
from utils.a161_sr_diag_k248 import ARMS, CAPS, GRAD_RTOL, SRDepthCase

PARENT = 'f2474b64994c49cb082e5803301c6381aa3582ef'
P0 = 'e87e714d248b6ecb9594c745416c5fe967f31570'
PRESETS = {'sr': (('imagenet', 'super_resolution'),)}
PROJECTS = Path(__file__).resolve().parents[1]
CARD = PROJECTS/'experiment_cards/A161_imagenet_sr_diag_k248_v2.md'
FINGERPRINTS = PROJECTS/'reports/20261210_a161_sr_diag_k248/observation_fingerprints_v1.json'
IMAGES = tuple(f'{n:05}' for n in range(10))
PHASES = ('prefix', *ARMS)
METRICS = paired_runner.METRICS
COUNTS = (*runtime.PHYSICAL, 'forwards', 'forward_attempts', 'optimizer_backward_attempts',
          'optimizer_backward_completed', 'input_vjp_attempts', 'input_jvp_attempts')
OFFLINE_COUNTS = ('H', 'Ht', 'backend_H', 'physical_vjp', 'physical_vjp_completed')
COMPARISONS = tuple((candidate, reference) for reference, candidate in combinations(ARMS, 2))
require = paired_runner.require
summary_row = paired_runner.summary_row
load_kernel, imagenet_artifacts = paired_runner.load_kernel, paired_runner.imagenet_artifacts
operator_ledger = paired_runner.operator_ledger


def validate_identity(args, identity, git):
    commit = identity['commit']
    require(args.preset == 'sr' and commit != PARENT and git('merge-base', PARENT, commit) == PARENT and
            git('merge-base', P0, PARENT) == P0, 'Expected ImageNet SR and full A161d/P0 ancestry')
    boundary = git('rev-list', '--ancestry-path', '--reverse', f'{PARENT}..{commit}').splitlines()[0]
    require(git('rev-list', '--parents', '-n', '1', boundary).split() == [boundary, PARENT],
            'The SR-depth candidate must directly descend from the frozen A161d implementation')
    identity.update(a161d_parent=PARENT, p0_ancestor=P0)


def verify_observations(cases, reference):
    require(tuple(case['image_id'] for case in cases) == tuple(reference) == IMAGES, 'A161d image set differs')
    for case in cases:
        observed = case['observation']
        require(observed['mask'] is None and observed['effective_measurements'] == 3 * 64 * 64 and
                observed['y'] == dict(sha256=reference[case['image_id']], shape=[1, 3, 64, 64], dtype='float32'),
                f'Archived A161d measurement differs for {case["key"]}')


def prepare(args, root, gates, execution, identity):
    config_path = root/'resolved_config.json'
    protocol = paired_runner.protocol
    controls = dict(caps=CAPS, projected_gradient_rtol=GRAD_RTOL, arms=list(ARMS),
                    parent_measurements=paired_runner.file_id(FINGERPRINTS))
    paired_runner.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD, controls)
    execution['operation'] = 'a161d_observation_identity'
    config = protocol.read(config_path)
    reference = protocol.read(FINGERPRINTS)
    require(reference['execution_commit'] == PARENT, 'A161d observation evidence uses another commit')
    cell = config['cells'][0]
    verify_observations(cell['cases'], reference['observation_y_sha256'])
    cell['replay'] = {'scalar': reference['first_image_scalar']}
    cell['sources']['replay_source'] = {key: reference[key] for key in ('archive_commit', 'source_path', 'source_sha256')}
    protocol.write(config_path, config)
    gates['a161d_observations'] = dict(status='passed', **reference)


def sampler_adapter(cell, case, cfg, parent_prefix):
    require(cfg['caps'] == CAPS and cfg['projected_gradient_rtol'] == GRAD_RTOL and cfg['arms'] == list(ARMS),
            'Frozen depth parameters differ')
    return SRDepthCase(cell, case, parent_prefix)


def finish_case(root, cell, row, adapter):
    row['depth_work'] = adapter.work
    require(set(row['arms']) == set(ARMS) and all(math.isfinite(arm['metrics'][key])
            for arm in row['arms'].values() for key in METRICS), 'A161 depth arm or metric missing')
    # Keep the known first-image scalar replay without executing a historical K1 arm.
    paired_runner.finish_case(root, cell, row, adapter)


def gate_summary(gates):
    return dict(paired_runner.gate_summary(gates), a161d_observations=gates.get('a161d_observations'),
                metrics=gates.get('metrics'), a114_regression=gates.get('a114_regression'))


def offline_operator_totals(gates):
    cpu_ledgers = [record['ledger'] for record in gates.get('cpu', {}).values()]
    target_ledgers = []
    for record in gates.get('target', {}).values():
        target_ledgers.extend(record.get(name) or {} for name in ('exact_calls', 'agreement_calls', 'observation_calls'))
        repeat = record.get('sr_repeat', {}).get('costs', {})
        attempts = repeat.get('physical_vjp_attempts', 0)
        target_ledgers.append(dict(Ht=attempts, physical_vjp=attempts,
                                   backend_H=repeat.get('physical_backend_forwards', 0),
                                   physical_vjp_completed=repeat.get('physical_vjp_completed', 0)))
    return {stage: {key: sum(ledger.get(key, 0) for ledger in ledgers) for key in OFFLINE_COUNTS}
            for stage, ledgers in (('cpu', cpu_ledgers), ('target', target_ledgers))}


def verify_budget(rows, total):
    require(tuple(row['case']['image_id'] for row in rows) == IMAGES and
            all(set(row['arms']) == set(ARMS) and tuple(row['depth_work']) ==
                tuple(arm for arm in row['arms'] if arm in CAPS) for row in rows) and
            total['forwards'] == total['forward_attempts'] == 3900 and
            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == 130 and
            total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0, 'ImageNet SR depth budget differs')


def depth_summary(rows, arm):
    points = [pt for row in rows for pt in row['traces'][arm]]
    updates = [pt['updates'] for pt in points]
    return dict(cap=CAPS[arm], timesteps=len(points), total_updates=sum(updates), mean_updates=mean(updates),
                updates_histogram=dict(sorted(Counter(updates).items())),
                terminal_states=dict(Counter(pt['stop'] for pt in points)),
                total_gradient_checks=sum(pt['gradient_checks'] for pt in points),
                total_line_probes=sum(pt['line_probes'] for pt in points),
                total_candidate_probes=sum(pt['candidate_probes'] for pt in points))


def csv_rows(root, rows):
    fields = ('case', 'image', 'observation_sha256', 'observation_origin', 'prefix_artifact_sha256',
              'initial_noise_sha256', 'entry_cpu_rng_sha256',
              'entry_cuda_rng_sha256', 'final_cpu_rng_sha256', 'final_cuda_rng_sha256',
              'prefix_seconds', 'wall_seconds',
              *(f'{arm}_{metric}' for arm in ARMS for metric in (*METRICS, 'seconds')),
              *(f'{arm}_{key}' for arm in PHASES for key in COUNTS),
              *(f'{arm}_{item}' for arm in CAPS for item in ('updates', 'gradient_checks', 'stops')),
              *(f'{arm}_minus_{ref}_{metric}' for arm, ref in COMPARISONS for metric in METRICS))
    with (root/'paired_per_image.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            pairing = row['pairing']
            entry_cuda, final_cuda = (':'.join(item['sha256'] for item in pairing[name])
                                      for name in ('entry_cuda_rng', 'final_cuda_rng'))
            depth = row['depth_work']
            writer.writerow([row['case'], row['image'], row['observation']['y']['sha256'],
                             row['observation']['origin'], pairing['prefix_artifact'], pairing['initial_noise']['sha256'],
                             pairing['entry_cpu_rng']['sha256'], entry_cuda,
                             pairing['final_cpu_rng']['sha256'], final_cuda, row['seconds']['prefix'],
                             row['wall_seconds']] +
                            [row['metrics'][arm][metric] if metric != 'seconds' else row['seconds'][arm]
                             for arm in ARMS for metric in (*METRICS, 'seconds')] +
                            [row['counts'][arm][key] for arm in PHASES for key in COUNTS] +
                            [value for arm in CAPS for value in (depth[arm]['updates'], depth[arm]['gradient_checks'],
                                '|'.join(f'{k}={v}' for k, v in sorted(depth[arm]['stops'].items())))] +
                            [row['metrics'][arm][metric] - row['metrics'][ref][metric]
                             for arm, ref in COMPARISONS for metric in METRICS])


def make_text(report):
    lines = [f'A161 ImageNet SR4 | {report["status"]} | {report["completed_cases"]}/10',
             f'Last phase {report["phase"]}; active case {report["case"]}',
             f'Total experiment seconds {report["total_experiment_seconds"]:.2f}']
    if 'error' in report:
        lines.append(report['error'])
    if report['completed_cases']:
        lines.append('PSNR / SSIM / LPIPS means, then median (mean) synchronized phase seconds')
        for arm in PHASES:
            q = report['quality'].get(arm, {})
            metrics = ' / '.join(f'{q[m]:.7f}' for m in ('psnr', 'ssim', 'lpips')) if q else ''
            timing = report['phase_seconds'][arm]
            lines.append(f'  {arm:6} {metrics:34} {timing["median"]:.2f} ({timing["mean"]:.2f})')
        lines.append('Strict W/T/L; raw candidate-minus-reference; paired sample bootstrap 95%')
        for comparison, metrics in report['paired'].items():
            for metric in ('psnr', 'ssim', 'lpips'):
                value = metrics[metric]
                lo, hi = value['interval_95']
                worst = value['worst']
                lines.append(f'  {comparison} {metric}: {value["mean_delta"]:+.7f} '
                             f'[{lo:+.7f}, {hi:+.7f}] {value["wins"]}/{value["ties"]}/{value["losses"]} '
                             f'worst {worst["image"]} ({worst["delta"]:+.7f})')
        lines.append('Phase totals in forward H / exact Ht / Resizer forwards / physical VJP / db4 W / db4 Wt order')
        keys = ('base_H_actions', 'base_adjoint_actions', 'physical_backend_forwards', 'physical_vjp_completed',
                'dwt_analysis', 'dwt_synthesis')
        for arm, counts in report['summed_phase_counts'].items():
            lines.append(f'  {arm}: ' + ' / '.join(str(counts[key]) for key in keys))
        for arm, depth in report['depth'].items():
            lines.append(f'  {arm}: {depth["total_updates"]} accepted updates, '
                         f'{depth["updates_histogram"]} updates/timestep, {depth["terminal_states"]}')
    lines.append(f'Executed denoiser forwards {report["sampling_totals"]["forwards"]}; '
                 f'optimizer backwards {report["sampling_totals"]["optimizer_backward_completed"]}')
    scope = 'recorded lower bounds' if report['costs_are_lower_bounds'] else 'recorded totals'
    lines.append(f'Offline operator gate {scope}: H / Ht / Resizer forwards / physical VJP attempts / completed')
    for stage, costs in report['offline_operator_totals'].items():
        lines.append(f'  {stage}: ' + ' / '.join(str(costs[key]) for key in OFFLINE_COUNTS))
    lines.append(f'Quality screen {report["quality_screen"]}')
    return '\n'.join(lines) + '\n'


def summarize(root, status, rows, config):
    completed = [row for row in rows if row['status'] == 'complete']
    report = dict(status, completed_cases=len(completed), planned_cases=10, arms=list(ARMS), sigma=.05,
                  study_identity={key: config.get(key) for key in ('code', 'manifest', 'parent_measurements',
                                                                  'software', 'caps', 'projected_gradient_rtol')},
                  total_experiment_seconds=status['wall_seconds'] + status.get('cpu_preflight_seconds', 0.),
                  configured_per_method=dict(forwards=300, optimizer_backwards=10),
                  configured_per_experiment=dict(forwards=3900, optimizer_backwards=130),
                  costs_are_lower_bounds=status['status'] != 'complete',
                  offline_operator_totals=offline_operator_totals(status.get('gates', {})),
                  sampling_totals={key: sum(count.get(key, 0) for row in rows
                                            for count in row.get('counts', {}).values()) for key in COUNTS},
                  failed_cases=[dict(case=row['case'], phase=row['phase'], counts=row.get('counts', {}),
                                     cost_is_lower_bound=row.get('cost_is_lower_bound', True))
                                for row in rows if row['status'] != 'complete'],
                  first_scalar_replay={row['image']: dict(scope=row.get('replay_scope'), results=row['parent_replay'])
                                       for row in rows if 'parent_replay' in row},
                  gpu_peak_allocated_bytes=max((row.get('gpu_peak_allocated_bytes', 0) for row in rows), default=0),
                  gpu_peak_reserved_bytes=max((row.get('gpu_peak_reserved_bytes', 0) for row in rows), default=0),
                  quality_screen='incomplete')
    if completed:
        pairs = {f'{arm}_minus_{ref}': paired_runner.paired(completed, arm, ref) for arm, ref in COMPARISONS}
        report.update(quality={arm: {metric: mean(row['metrics'][arm][metric] for row in completed)
                                     for metric in METRICS} for arm in ARMS},
                      paired=pairs, depth={arm: depth_summary(completed, arm) for arm in CAPS},
                      phase_seconds={arm: dict(mean=mean(row['seconds'][arm] for row in completed),
                                               median=median(row['seconds'][arm] for row in completed))
                                     for arm in PHASES},
                      mean_method_equivalent_seconds={arm: mean(row['seconds']['prefix'] + row['seconds'][arm]
                                                               for row in completed) for arm in ARMS},
                      summed_phase_counts={arm: {key: sum(row['counts'][arm][key] for row in completed)
                                                  for key in COUNTS} for arm in PHASES})
        if status['status'] == 'complete' and len(completed) == 10:
            candidates = []
            for arm in CAPS:
                comparison = pairs[f'{arm}_minus_scalar']
                if (comparison['psnr']['mean_delta'] >= .10 and comparison['psnr']['wins'] >= 7 and
                        comparison['ssim']['mean_delta'] >= 0 and comparison['lpips']['mean_delta'] <= 0):
                    candidates.append(arm)
            report.update(quality_screen='candidate' if candidates else 'no_joint_candidate',
                          candidates=candidates)
    paired_runner.save(root/'summary.json', report)
    (root/'SUMMARY.txt').write_text(make_text(report))
    csv_rows(root, completed)
