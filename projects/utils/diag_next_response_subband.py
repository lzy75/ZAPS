"""A164's frozen panel with one scalar and two matched next-response suffixes."""
from collections import Counter
import csv
from pathlib import Path
import shutil
from statistics import mean, median

from utils import diag_a164_alpha_diag as a164
from utils import next_response_subband as method

PARENT = '540bfeeeda8595b5708f6f1c8e7d84f303d12c1b'
ARCHIVE = '35e0f9176cc1c6050806b23c245d9def4765c8df'
a162 = a164.a162
PRESET, PRESETS, IMAGES = a164.PRESET, a164.PRESETS, a164.IMAGES
require, paired, runtime, p0 = a164.require, a164.paired, a164.runtime, a164.p0
load_kernel, operator_ledger = a164.load_kernel, a164.operator_ledger
imagenet_artifacts, gate_summary, summary_row = a164.imagenet_artifacts, a164.gate_summary, a164.summary_row
ARMS = ('scalar', *method.TRUE_ARMS)
PHASES = ('prefix', *ARMS)
COMPARISONS = (('real_scalar', 'scalar'), ('real_subband', 'scalar'), ('real_subband', 'real_scalar'))
CARD = a162.PROJECTS / 'experiment_cards/next_response_subband_v1.md'
REFERENCE = a162.PROJECTS / 'reports/20261214_next_response/a164_scalar.csv'
REFERENCE_SHA = '0447556914d50a46eb6ac5d44e934c6e6be13b6bdb3020b20cadb6ec06fb3093'
EXTRA = len(method.POSITIONS) * method.EVALS
TOTAL_F = 20 * (270 + 3 * 30 + 2 * EXTRA)
TOTAL_B = 20 * (9 + len(ARMS))
CONTROLS = dict(arms=list(ARMS), source_positions=list(method.POSITIONS), bands=list(method.BANDS),
                probe_fraction=method.PROBE_FRACTION, check_fractions=list(method.CHECK_FRACTIONS),
                probes_per_position=method.EVALS, a164_archive=ARCHIVE)


def validate_identity(args, identity, git):
    require(args.preset == PRESET and identity['commit'] != PARENT and
            git('merge-base', PARENT, identity['commit']) == PARENT,
            'Next-response panel requires the frozen A164 ancestry')
    identity['a164_parent'] = PARENT


def configured_cells(args, manifest, presets):
    reference = paired.file_id(REFERENCE, REFERENCE_SHA)
    with Path(reference['path']).open(newline='') as file:
        rows = list(csv.DictReader(file))
    indexed = {row['case']: row for row in rows}
    cells = a162.configured_cells(args, manifest, presets)
    keys = {case['key'] for cell in cells for case in cell['cases']}
    require(len(rows) == len(indexed) == 20 and set(indexed) == keys, 'A164 scalar reference coverage differs')
    for cell in cells:
        for case in cell['cases']:
            row = indexed[case['key']]
            require(case['image_sha256'] == row['image_sha256'], 'A164 image fingerprint differs')
            case['a164_observation_sha256'] = row['observation_sha256']
            case['historical_quality'] = {'scalar': {m: float(row[f'scalar_{m}']) for m in paired.REPLAY_LIMITS}}
    return cells


def observation(case, truth, *, op):
    payload, meta, gate = a162.imagenet_observation(case, truth, op=op)
    require(meta['y']['sha256'] == case['a164_observation_sha256'], 'A164 frozen observation fingerprint differs')
    return payload, meta, gate


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need at least 3 GiB for next-response artifacts')
    references = dict(A164=paired.file_id(REFERENCE, REFERENCE_SHA),
                      frozen_assets=paired.file_id(a164.REFERENCE, a164.REFERENCE_SHA256))
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(next_response=CONTROLS, reference=references),
                          configure=configured_cells, imagenet_observer=observation, extra_packages=('scipy',))


class NextResponseCase(runtime.PresetCase):
    def __init__(self, cell, case, parent_prefix):
        super().__init__(cell, case, None, parent_prefix)
        offset = (int(case['image_id']) + (case['task'] == 'motion_deblur')) % len(ARMS)
        self.arms = ARMS[offset:] + ARMS[:offset]
        require(tuple(t for t in self.grid[:-1] if t in method.POSITIONS) == method.POSITIONS,
                'Lookahead source timesteps differ from frozen grid')

    @staticmethod
    def native_arm(_arm):
        return runtime.PresetCase.native_arm('scalar')

    @staticmethod
    def diagonal(_arm):
        return None

    def next_policy(self, arm):
        policy = method.policy(arm)
        if policy is None:
            return None, None
        calls = []
        for index, t in enumerate(self.grid):
            calls.append(t)
            if t in method.POSITIONS:
                calls.extend([self.grid[index + 1]] * method.EVALS)
        return (method.POSITIONS, policy), calls

    def verify_suffix(self, arm, trace, counts, observation):
        p0.verify_trace(self.native_arm(arm), trace, self.grid, observation['effective_measurements'])
        selected = [point for point in trace if 'next_response' in point]
        expected = () if arm == 'scalar' else method.POSITIONS
        require(tuple(point['t'] for point in selected) == expected, 'Lookahead positions differ')
        for point in selected:
            prop = point['next_response']
            candidates = prop['measured_candidates']
            initial, final = prop['target_loss_initial'], prop['target_loss_final']
            fraction = prop['applied_fraction']
            require(prop['lookahead_F'] == method.EVALS and prop['response_t'] == point['next_t'] and
                    tuple(c['fraction'] for c in candidates) == method.CHECK_FRACTIONS and
                    (arm != 'real_scalar' or len(set(prop['proposed_gain_offsets'])) == 1) and
                    all(-1. <= gain <= 1. for gain in prop['proposed_gain_offsets']),
                    'Lookahead trace, positions or coefficient bound differs')
            if fraction:
                chosen = next(c for c in candidates if c['fraction'] == fraction)
                require(final == chosen['loss'] and final < initial - chosen['tolerance'] and
                        prop['relative_displacement'] > 0., 'Lookahead accepted an invalid update')
            else:
                require(final == initial and prop['relative_displacement'] == 0. and
                        not any(prop['applied_gain_offsets']), 'Lookahead scalar fallback differs')
        net_H = method.EVALS * len(selected)
        extra = dict(base_H_actions=net_H, dwt_analysis=len(selected),
                     dwt_synthesis=len(method.BANDS) * len(selected))
        if self.task == 'super_resolution':
            extra['physical_backend_forwards'] = net_H
        baseline = dict(counts)
        for key, amount in extra.items():
            baseline[key] -= amount
        runtime.check_budget(baseline, 1, self.grid, self.task, trace=trace)
        return sum(bool(point['next_response']['applied_fraction']) for point in selected)


def sampler_adapter(cell, case, config, parent_prefix):
    require(config['next_response'] == CONTROLS, 'Lookahead solver configuration differs')
    a162.verify_motion_provenance(case, parent_prefix)
    return NextResponseCase(cell, case, parent_prefix)


def finish_case(root, cell, row, adapter):
    case = row['case']
    require(row['observation']['y']['sha256'] == case['a164_observation_sha256'], 'A164 observation changed')
    a162.finish_case(root, cell, row, adapter, arms=ARMS)
    row['historical_reference'] = dict(archive_commit=ARCHIVE, execution_commit=PARENT,
                                       inherited_assets=cell['reference'])
    row['replay_scope'] = 'A164 frozen per-image scalar metrics'
    row['phase'] = 'historical_replay'
    paired.save(root / 'cases' / case['key'] / 'run.json', row)
    require(row['historical_replay']['scalar']['passed'], 'A164 scalar run differs')
    row['phase'] = 'complete'


def verify_budget(rows, total):
    require(tuple((row['case']['task'], row['case']['image_id']) for row in rows) ==
            tuple((task, image) for _, task in PRESETS[PRESET] for image in IMAGES)
            and total['forwards'] == total['forward_attempts'] == TOTAL_F
            and total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == TOTAL_B
            and total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0, 'Panel ledger differs')
    for row in rows:
        sr = row['case']['task'] == 'super_resolution'
        for phase in PHASES:
            count = row['counts'][phase]
            n = 270 if phase == 'prefix' else 30
            extra = EXTRA if phase in method.TRUE_ARMS else 0
            require(count['forwards'] == n + extra, 'Unexpected phase forward count')
            replays = n - count['optimizer_backward_completed'] if sr else 0
            backend = count['base_H_actions'] + count['physical_vjp_attempts'] + replays if sr else 0
            require((count['resizer_backward_replays'], count['physical_backend_forwards']) == (replays, backend),
                    'Lookahead Resizer ledger differs')


def verdict(task, pairs):
    versus_scalar = pairs['real_subband_minus_scalar']
    versus_real = pairs['real_subband_minus_real_scalar']

    def quality(row):
        return row['ssim']['mean_delta'] >= 0. and row['lpips']['mean_delta'] <= 0.

    if task == 'super_resolution':
        return all(quality(row) and row['psnr']['mean_delta'] >= .10 and row['psnr']['wins'] >= 8
                   for row in (versus_scalar, versus_real))
    gain = pairs['real_scalar_minus_scalar']['psnr']['mean_delta']
    measured = versus_scalar['psnr']['mean_delta']
    return dict(noninferior=quality(versus_scalar) and measured >= 0.,
                retains_real_scalar_gain=None if gain <= 0. else measured >= .90 * gain)


def summarize(root, status, rows, config):
    completed = [row for row in rows if row['status'] == 'complete']
    complete = status['status'] == 'complete'
    totals = {key: sum(count.get(key, 0) for row in rows for count in row.get('counts', {}).values())
              for key in a162.COUNTS}
    report = dict(status, completed_cases=len(completed), planned_cases=20,
                  configured_totals=dict(forwards=TOTAL_F, optimizer_backwards=TOTAL_B),
                  configured_per_method=dict(scalar=300, real_scalar=300 + EXTRA, real_subband=300 + EXTRA),
                  reference=config.get('reference'), code=config.get('code'), sampling_totals=totals,
                  costs_are_lower_bounds=not complete, groups={},
                  failed_cases=[dict(case=row['case'], phase=row.get('phase'), counts=row.get('counts', {}))
                                for row in rows if row['status'] != 'complete'])
    lines = [f'Next response | {status["status"]} | {len(completed)}/20 cases',
             f'Actual denoiser {totals["forwards"]}/{TOTAL_F}; optimizer backward '
             f'{totals["optimizer_backward_completed"]}/{TOTAL_B}']
    if 'error' in status:
        lines.append(status['error'])
    for _, task in PRESETS[PRESET]:
        members = [row for row in completed if row['group'] == f'imagenet_{task}']
        if not members:
            continue
        pairs = {f'{arm}_minus_{ref}': paired.paired(members, arm, ref) for arm, ref in COMPARISONS}
        timing = {arm: median((row['seconds']['prefix'] + row['seconds'][arm]) /
                              (row['seconds']['prefix'] + row['seconds']['scalar']) for row in members)
                  for arm in ARMS}
        quality = {arm: {metric: mean(row['metrics'][arm][metric] for row in members)
                         for metric in paired.METRICS} for arm in ARMS}
        acceptance = {}
        for arm in method.TRUE_ARMS:
            points = [pt['next_response'] for row in members for pt in row['traces'][arm] if 'next_response' in pt]
            acceptance[arm] = dict(positions=len(points), by_fraction=dict(Counter(
                str(pt['applied_fraction']) for pt in points)),
                fit_status=dict(Counter(pt['fit_status'] for pt in points)),
                mean_loss_drop=mean(pt['target_loss_initial'] - pt['target_loss_final'] for pt in points),
                median_relative_displacement=median(pt['relative_displacement'] for pt in points))
        result = verdict(task, pairs) if complete else None
        report['groups'][task] = dict(quality=quality, paired=pairs, accepted=acceptance, verdict=result,
                                      scalar_replay={row['image']: row['historical_replay']['scalar'] for row in members},
                                      median_time_ratio=timing)
        lines.append(f'{task} | {len(members)}/10 | screen={result}')
        for arm in ARMS:
            scores = ' / '.join(f'{quality[arm][metric]:.6f}' for metric in a162.QUALITY)
            lines.append(f'  {arm}: {scores} | {timing[arm]:.3f}x | acceptance={acceptance.get(arm)}')
        for comparison, outcomes in pairs.items():
            psnr = outcomes['psnr']
            lines.append(f'  {comparison}: ΔPSNR {psnr["mean_delta"]:+.4f}, {psnr["wins"]}/{len(members)} wins')
    sr = report['groups'].get('super_resolution', {}).get('verdict')
    motion = report['groups'].get('motion_deblur', {}).get('verdict')
    report['joint_candidate'] = bool(sr and motion and motion['noninferior'] and
                                     motion['retains_real_scalar_gain'] is not False)
    lines.append(f'Joint candidate for independent holdout: {report["joint_candidate"]}')
    paired.save(root / 'summary.json', report)
    (root / 'SUMMARY.txt').write_text('\n'.join(lines) + '\n')
    a162.write_csv(root, completed, arms=ARMS, phases=PHASES, comparisons=COMPARISONS)
