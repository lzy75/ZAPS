"""A162 ImageNet SR4 and motion paired experiment on the reviewed A161 runner."""
from collections import Counter
import csv
from itertools import combinations
import math
from pathlib import Path
from statistics import mean, median

from utils import a161_anchor_runtime as runtime
from utils import a161_imagenet as p0
from utils import a162_anchored_subband as subband
from utils import diag_a161_scalar_anchor as paired
from utils import diag_a161_sr_diag_k248 as depth

PARENT = '638eb6262aeb3a992d431f02f2ac83df8877df37'
PRESET = 'imagenet-sr-motion'
PRESETS = {PRESET: (('imagenet', 'super_resolution'), ('imagenet', 'motion_deblur'))}
ARMS = ('scalar', 'K1', 'subband')
PHASES = ('prefix', *ARMS)
PAIRS = (('K1', 'scalar'), ('subband', 'scalar'), ('subband', 'K1'))
IMAGES = depth.IMAGES
COUNTS = (*depth.COUNTS, 'resizer_backward_replays')
METRICS = paired.METRICS
QUALITY = ('psnr', 'ssim', 'lpips')
PROJECTS = paired.PROJECTS
CARD = PROJECTS/'experiment_cards/A162_anchored_subband_v2.md'
REFERENCE = PROJECTS/'reports/20261210_a162_anchored_subband/paired_reference_v1.json'
CONTROLS = dict(arms=list(ARMS), bands=list(subband.BANDS), rho=subband.RHO,
                max_gain_ratio=subband.MAX_GAIN_RATIO, reconstruction_rtol=subband.RTOL)
require = paired.require
load_kernel, operator_ledger = paired.load_kernel, paired.operator_ledger
imagenet_artifacts = paired.imagenet_artifacts


def summary_row(row):
    return dict(paired.summary_row(row), image_sha256=row['case']['image_sha256'],
                historical_quality=row['case'].get('historical_quality'))


def validate_identity(args, identity, git):
    require(args.preset == PRESET and identity['commit'] != PARENT and
            git('merge-base', PARENT, identity['commit']) == PARENT,
            'A162 requires the SR/motion panel and the reviewed A161 ancestry')
    identity['a161_depth_parent'] = PARENT


def configured_cells(args, manifest, presets):
    reference = paired.protocol.read(REFERENCE)
    cells = paired.configured_cells(args, manifest, presets)
    for cell, name in zip(cells, ('sr', 'motion')):
        parent = reference[name]
        require(tuple(parent['cases']) == IMAGES, 'A162 historical images differ')
        cell['reference'] = {k: parent[k] for k in ('archive_commit', 'sources', 'execution_commit')}
        cell.update(replay=None, scalar_replay=None)
        if name == 'motion':
            desc = parent['kernel']
            kernel = Path(args.motion_parent)/'motion_kernel.npy' if args.motion_parent else desc['path']
            cell['kernel'] = paired.file_id(args.motion_kernel or kernel, desc['sha256'])
        for case in cell['cases']:
            frozen = parent['cases'][case['image_id']]
            case['historical_quality'] = frozen['history']
            if name == 'sr':
                case['historical_y_sha256'] = frozen['y_sha256']
            else:
                require(all(case[k] == frozen[k] for k in ('seed', 'key', 'image_sha256')),
                        'A114 ImageNet motion case identity differs')
                case['measurement_seed'] = frozen['measurement_seed']
                desc = frozen['y_archive']
                location = (Path(args.motion_parent)/'observations'/case['key']/'y.pt'
                            if args.motion_parent else desc['path'])
                case['frozen_y_archive'] = paired.file_id(location, desc['sha256'])
    return cells


def imagenet_observation(case, truth, *, op):
    if case['task'] == 'super_resolution':
        require(case.get('historical_y_sha256'), f'Missing A161d SR input fingerprint for {case["key"]}')
        payload, observed, gate = p0.observation(case, truth, op=op)
        require(observed['y']['sha256'] == case['historical_y_sha256'] and
                observed['mask'] is None and observed['effective_measurements'] == 3 * 64 * 64,
                'Frozen A161d SR measurement differs')
        return payload, observed, gate

    archive = case.get('frozen_y_archive')
    require(case['task'] == 'motion_deblur' and archive,
            f'Missing A114 motion observation archive for {case["key"]}')
    return a114_observation(truth, op, archive)


def a114_observation(truth, op, archive):
    import torch

    with torch.no_grad():
        mean = op.H(truth)
        saved = torch.load(paired.file_id(archive['path'], archive['sha256'])['path'],
                           map_location='cpu', weights_only=True)
        require(isinstance(saved, dict) and set(saved) == {'y'} and isinstance(saved['y'], torch.Tensor),
                'Invalid A114 observation archive')
        y = saved['y']
        require(y.shape == mean.shape == (1, 3, 256, 256) and y.dtype == mean.dtype == torch.float32
                and bool(torch.isfinite(y).all()), 'Invalid A114 observation tensor')
        noise = (y - mean) / paired.SIGMA
        rms = float((y.double() - mean.double()).square().mean().sqrt())
        require(abs(rms / paired.SIGMA - 1.) <= .04, 'Frozen A114 noise RMS differs')
    payload = dict(y=y, mean=mean, mask=None, standard_noise=noise)
    metadata = {key: p0.tensor_id(value) if value is not None else None for key, value in payload.items()}
    metadata.update(effective_measurements=y.numel(), observed_noise_rms=rms,
                    archive=archive, origin='A114 archived y; centered noise derived from CPU H')
    return payload, metadata, p0.operator_gate(op, truth)


def prepare(args, root, gates, execution, identity):
    import shutil

    require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need at least 3 GiB for A162 artifacts')
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(subband=CONTROLS, reference=paired.file_id(REFERENCE)),
                          configure=configured_cells, imagenet_observer=imagenet_observation,
                          extra_packages=('scipy',))


class SubbandCase(runtime.PresetCase):
    def __init__(self, cell, case, parent_prefix):
        super().__init__(cell, case, None, parent_prefix)
        offset = (int(case['image_id']) + (case['task'] == 'motion_deblur')) % len(ARMS)
        self.arms = ARMS[offset:] + ARMS[:offset]

    def diagonal(self, arm):
        return runtime.anchored_update(None) if arm == 'K1' else None

    def response_update(self, arm):
        return subband.update if arm == 'subband' else None

    def verify_suffix(self, arm, trace, counts, observation):
        if arm != 'subband':
            return super().verify_suffix(arm, trace, counts, observation)
        p0.verify_trace(self.native_arm('scalar'), [dict(pt, status='CLOSED_SCALAR') for pt in trace],
                        self.grid, observation['effective_measurements'])
        for pt in trace:
            accepted = pt['status'] == 'SUBBAND_ACCEPTED'
            gamma = pt['scalar']['gamma']
            require((accepted or pt['status'] == 'SCALAR_FALLBACK') and
                    len(pt['gains']) == len(subband.BANDS) and
                    all(0 <= gain <= subband.MAX_GAIN_RATIO * gamma for gain in pt['gains']) and
                    pt['band_H'] in (0, 3) and pt['gate_H'] in (0, 2) and pt['analysis'] in (0, 1) and
                    pt['synthesis'] in (0, 4, 5) and
                    (not pt['gate_H'] or (pt['band_H'], pt['synthesis']) == (3, 5)),
                    'Subband step used unexpected actions or gains')
            if accepted:
                require(pt['gate_H'] == 2 and pt['proxy_final'] < pt['proxy_initial'] and
                        pt['proxy_final'] + pt['ridge_penalty'] <= pt['proxy_initial'], 'Subband proxy gate failed')
            else:
                require(pt['gains'] == [gamma] * len(subband.BANDS), 'Scalar fallback gains differ')
        verify_subband_ledger(trace, counts, self.grid, self.task, legacy_sr=self.legacy)
        return sum(pt['status'] == 'SUBBAND_ACCEPTED' for pt in trace)


def verify_subband_ledger(trace, counts, grid, task, *, legacy_sr=False):
    net_h = sum(pt['band_H'] + pt['gate_H'] - 1 for pt in trace)
    require(net_h <= len(subband.BANDS) * len(trace), 'Exceeded subband physical budget')
    scalar_counts = dict(counts)
    changes = dict(base_H_actions=net_h, dwt_analysis=sum(pt['analysis'] for pt in trace),
                   dwt_synthesis=sum(pt['synthesis'] for pt in trace))
    if task == 'super_resolution':
        changes['physical_backend_forwards'] = net_h
    for key, change in changes.items():
        scalar_counts[key] -= change
    runtime.check_budget(scalar_counts, 1, grid, task, legacy_sr, trace=[dict(status='CLOSED_SCALAR')])


def sampler_adapter(cell, case, config, parent_prefix):
    require(config['subband'] == CONTROLS, 'Frozen A162 controls differ')
    verify_motion_provenance(case, parent_prefix)
    return SubbandCase(cell, case, parent_prefix)


def verify_motion_provenance(case, parent_prefix):
    if case['task'] == 'motion_deblur':
        archive = case.get('frozen_y_archive')
        require(parent_prefix is None and archive and case.get('observation', {}).get('archive') == archive,
                f'A114 motion provenance differs for {case["key"]}')


def finish_case(root, cell, row, adapter, *, arms=ARMS):
    case = row['case']
    require(set(row['arms']) == set(arms) and all(math.isfinite(arm['metrics'][m])
            for arm in row['arms'].values() for m in METRICS), 'Paired arm or metric missing')
    row['historical_replay'] = {arm: paired.replay(row['arms'][arm]['metrics'], expected)
                                for arm, expected in case['historical_quality'].items()}
    paired.finish_case(root, cell, row, adapter)
    row['historical_reference'] = cell['reference']
    row['replay_scope'] = ('A114 archive observation and per-image scalar/K1 metric replay'
                           if case['task'] == 'motion_deblur'
                           else 'A161d observation fingerprint and per-image scalar/K1 metric replay')


def gate_summary(gates):
    summary = depth.gate_summary(gates)
    summary['offline_operator_totals'] = depth.offline_operator_totals(summary)
    return summary


def verify_budget(rows, total):
    verify_panel_budget(rows, total, PHASES, 'A162')


def verify_panel_budget(rows, total, phases, experiment):
    require(tuple((row['case']['task'], row['case']['image_id']) for row in rows) ==
            tuple((task, image) for _, task in PRESETS[PRESET] for image in IMAGES) and
            total['forwards'] == total['forward_attempts'] == 7200 and
            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == 240 and
            total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0,
            f'{experiment} panel or denoiser ledger differs')
    for row in rows:
        sr = row['case']['task'] == 'super_resolution'
        for phase in phases:
            count = row['counts'][phase]
            replays = count['forwards'] - count['optimizer_backward_completed'] if sr else 0
            backend = (count['base_H_actions'] + count['physical_vjp_attempts'] + replays) if sr else 0
            require((count['resizer_backward_replays'], count['physical_backend_forwards']) == (replays, backend),
                    f'{experiment} Resizer ledger differs for {row["case"]["key"]}/{phase}')


def screen(task, pairs, old_gain, history_passed, active, timing_ratio):
    gain = pairs['subband_minus_scalar']
    k1 = pairs['K1_minus_scalar']
    if not history_passed:
        return 'historical_replay_differs'
    if not active:
        return 'scalar_equivalent'
    if timing_ratio > 1.10:
        return 'overhead_exceeds_gate'
    if task == 'super_resolution':
        pass_psnr = gain['psnr']['mean_delta'] >= .10
    else:
        if k1['psnr']['mean_delta'] <= 0:
            return 'K1_gain_unconfirmed'
        pass_psnr = gain['psnr']['mean_delta'] >= .9 * max(old_gain['psnr'], k1['psnr']['mean_delta'])
    passed = (pass_psnr and gain['psnr']['wins'] >= 7 and gain['psnr']['worst']['delta'] >= -.25 and
              gain['ssim']['mean_delta'] >= 0 and gain['ssim']['worst']['delta'] >= -.02 and
              gain['lpips']['mean_delta'] <= 0 and gain['lpips']['worst']['delta'] <= .03)
    if task == 'motion_deblur':
        # Preserve 90% of the observed historical/current K1 gain in all quality columns.
        for metric in ('ssim', 'lpips'):
            sign = 1 if metric == 'ssim' else -1
            passed &= sign * gain[metric]['mean_delta'] >= .9 * max(
                0., sign * k1[metric]['mean_delta'], sign * old_gain[metric])
    if passed:
        return 'candidate'
    if (gain['psnr']['mean_delta'] < -.05 or gain['psnr']['worst']['delta'] < -.25 or
            gain['ssim']['mean_delta'] < -.002 or gain['ssim']['worst']['delta'] < -.02 or
            gain['lpips']['mean_delta'] > .003 or gain['lpips']['worst']['delta'] > .03):
        return 'regression'
    return 'below_screen'


def summarize(root, status, rows, config):
    summarize_panel(root, status, rows, config, title='A162', candidate='subband', screen_cell=screen)


def summarize_panel(root, status, rows, config, *, title, candidate, screen_cell, trace_summary=None):
    arms = ('scalar', 'K1', candidate)
    phases = ('prefix', *arms)
    comparisons = tuple((arm, ref) for ref, arm in combinations(arms, 2))
    completed = [row for row in rows if row['status'] == 'complete']
    offline = status.get('gates', {}).get('offline_operator_totals', depth.offline_operator_totals({}))
    report = dict(status, completed_cases=len(completed), planned_cases=20,
                  study_identity={k: config.get(k) for k in ('code', 'card', 'manifest', 'reference', 'software', candidate)},
                  total_experiment_seconds=status['wall_seconds'] + status.get('cpu_preflight_seconds', 0.),
                  completed_sampling_seconds=sum(row['seconds'][phase] for row in completed for phase in phases),
                  configured_per_method=dict(forwards=300, optimizer_backwards=10),
                  configured_per_experiment=dict(forwards=7200, optimizer_backwards=240),
                  sampling_totals={k: sum(count.get(k, 0) for row in rows for count in row.get('counts', {}).values())
                                   for k in COUNTS}, costs_are_lower_bounds=status['status'] != 'complete',
                  offline_operator_totals=offline,
                  failed_cases=[dict(case=row['case'], phase=row['phase'], counts=row.get('counts', {}))
                                for row in rows if row['status'] != 'complete'],
                  gpu_peak_reserved_bytes=max((row.get('gpu_peak_reserved_bytes', 0) for row in rows), default=0),
                  groups={})
    lines = [f'{title} ImageNet SR4 and motion | {status["status"]} | {len(completed)}/20',
             f'Wall seconds {report["total_experiment_seconds"]:.2f} | denoiser {report["sampling_totals"]["forwards"]} '
             f'| optimizer backward {report["sampling_totals"]["optimizer_backward_completed"]}',
             f'Completed-case sampling seconds {report["completed_sampling_seconds"]:.2f}']
    if 'error' in status:
        lines.append(status['error'])
    for _, task in PRESETS[PRESET]:
        members = [row for row in completed if row['group'] == f'imagenet_{task}']
        if not members:
            continue
        pairs = {f'{arm}_minus_{ref}': paired.paired(members, arm, ref) for arm, ref in comparisons}
        points = [pt for row in members for pt in row['traces'][candidate]]
        historical = [row['historical_replay'] for row in members]
        old_gain = {m: mean(row['historical_quality']['K1'][m] - row['historical_quality']['scalar'][m]
                            for row in members) for m in QUALITY}
        ratio = median((r['seconds']['prefix'] + r['seconds'][candidate]) /
                       (r['seconds']['prefix'] + r['seconds']['scalar']) for r in members)
        observed = sum(pt['status'] == f'{candidate.upper()}_ACCEPTED' for pt in points)
        decision = (screen_cell(task, pairs, old_gain,
                                all(item['passed'] for row in historical for item in row.values()), observed, ratio)
                    if status['status'] == 'complete' and len(members) == 10 else 'incomplete')
        verdict = decision['verdict'] if isinstance(decision, dict) else decision
        group = dict(pairs=len(members), quality={arm: {metric: mean(row['metrics'][arm][metric] for row in members)
                    for metric in METRICS} for arm in arms}, paired=pairs, historical_K1_gain=old_gain,
                    historical_reference=members[0].get('historical_reference'),
                    replay_scope=members[0].get('replay_scope'),
                    historical_replay={r['image']: r['historical_replay'] for r in members},
                    **{f'{candidate}_reasons': dict(Counter(pt['reason'] for pt in points))},
                    summed_phase_counts={phase: {k: sum(row['counts'][phase][k] for row in members) for k in COUNTS}
                                         for phase in phases},
                    mean_phase_seconds={phase: mean(row['seconds'][phase] for row in members) for phase in phases},
                    median_paired_full_clock_ratio=ratio, verdict=verdict)
        if trace_summary is not None:
            group['coefficient_audit'] = trace_summary(points)
            group['coefficient_audit_by_image'] = {
                row['image']: trace_summary(row['traces'][candidate]) for row in members}
        report['groups'][task] = group
        lines.append(f'{task} | {verdict} | {candidate}/scalar method-equivalent wall ratio {ratio:.4f}')
        if isinstance(decision, dict):
            group['screen'] = decision
            if decision['flags']:
                lines.append('  Screen flags ' + ', '.join(decision['flags']))
            if decision['k1_unconfirmed_metrics']:
                lines.append('  Unconfirmed K1 metrics ' + ', '.join(decision['k1_unconfirmed_metrics']))
        fields = ('base_H_actions', 'base_adjoint_actions', 'physical_backend_forwards',
                  'resizer_backward_replays', 'physical_vjp_completed')
        lines.append('  Sampling totals H / Ht / Resizer forwards / Resizer backward replays / physical VJP')
        prefix_cost = group['summed_phase_counts']['prefix']
        lines.append('  shared prefix ' + ' / '.join(str(prefix_cost[key]) for key in fields))
        for arm in arms:
            phase = group['summed_phase_counts'][arm]
            values = ' / '.join(f'{group["quality"][arm][m]:.6f}' for m in QUALITY)
            lines.append(f'  {arm} PSNR / SSIM / LPIPS {values} | ' +
                         ' / '.join(str(phase[key]) for key in fields))
        for label, comparison in pairs.items():
            for metric in QUALITY:
                value = comparison[metric]
                lines.append(f'  {label} {metric} {value["mean_delta"]:+.6f} '
                             f'{value["wins"]}/{value["ties"]}/{value["losses"]} '
                             f'worst {value["worst"]["image"]} {value["worst"]["delta"]:+.6f}')
    report['quality_screen'] = ('incomplete' if status['status'] != 'complete' else
                                'candidate' if all(
                                    report['groups'].get(task, {}).get('verdict') == 'candidate'
                                    for _, task in PRESETS[PRESET]) else 'joint_screen_not_met')
    lines.append('Offline gates H / Ht / Resizer forwards / physical VJP attempts / completed')
    for stage, ledger in offline.items():
        lines.append(f'  {stage}: ' + ' / '.join(str(ledger[key]) for key in depth.OFFLINE_COUNTS))
    lines.append(f'Joint quality screen {report["quality_screen"]}')
    paired.save(root/'summary.json', report)
    (root/'SUMMARY.txt').write_text('\n'.join(lines) + '\n')
    write_csv(root, completed, arms=arms, phases=phases, comparisons=comparisons)


def write_csv(root, rows, *, arms=ARMS, phases=PHASES, comparisons=PAIRS):
    fields = ('case', 'group', 'image', 'image_sha256', 'observation_sha256', 'prefix_sha256',
              'initial_sha256', 'entry_cpu_rng_sha256', 'entry_cuda_rng_sha256',
              'final_cpu_rng_sha256', 'final_cuda_rng_sha256', 'prefix_seconds', 'wall_seconds',
              *(f'{arm}_{m}' for arm in arms for m in (*METRICS, 'seconds')),
              *(f'{arm}_{k}' for arm in phases for k in COUNTS),
              *(f'{arm}_minus_{ref}_{m}' for arm, ref in comparisons for m in METRICS))
    with (root/'paired_per_image.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in rows:
            pair = row['pairing']
            entry_cuda, final_cuda = (':'.join(item['sha256'] for item in pair[key])
                                      for key in ('entry_cuda_rng', 'final_cuda_rng'))
            writer.writerow([row[k] for k in ('case', 'group', 'image', 'image_sha256')] +
                            [row['observation']['y']['sha256'], pair['prefix_artifact'], pair['initial_noise']['sha256'],
                             pair['entry_cpu_rng']['sha256'], entry_cuda, pair['final_cpu_rng']['sha256'], final_cuda,
                             row['seconds']['prefix'], row['wall_seconds']] +
                            [item for arm in arms for item in (*[row['metrics'][arm][m] for m in METRICS], row['seconds'][arm])] +
                            [row['counts'][arm][k] for arm in phases for k in COUNTS] +
                            [row['metrics'][arm][m] - row['metrics'][ref][m] for arm, ref in comparisons for m in METRICS])
