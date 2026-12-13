"""Eight paired suffixes on the immutable A164 ImageNet two-cell protocol."""
from collections import Counter
import csv
from functools import partial
import math
from pathlib import Path
import shutil
from statistics import mean, median
from time import perf_counter

from utils import diag_a164_alpha_diag as a164
from utils import k1_step_controls as method

PARENT = '540bfeeeda8595b5708f6f1c8e7d84f303d12c1b'
A164_ARCHIVE = '35e0f9176cc1c6050806b23c245d9def4765c8df'
A164_DEVICE = dict(uuid='GPU-e21d8c3c-cde6-c10f-878d-b20a4ded1742', torch='2.6.0+cu118')
A161D_ARCHIVE = '511b61a134435d5941e4975aa31b22eb025893f3'
a162 = a164.a162
PRESET, PRESETS, IMAGES = a164.PRESET, a164.PRESETS, a164.IMAGES
require, paired, runtime, p0 = a164.require, a164.paired, a164.runtime, a164.p0
load_kernel, operator_ledger = a164.load_kernel, a164.operator_ledger
imagenet_artifacts, gate_summary, summary_row = a164.imagenet_artifacts, a164.gate_summary, a164.summary_row
ARMS = ('scalar', 'K1', *method.CANDIDATES)
PHASES = ('prefix', *ARMS)
CARD = a162.PROJECTS / 'experiment_cards/imagenet_k1_step_controls_v1.md'
REFERENCE_DIR = a162.PROJECTS / 'reports/20261213_k1_step_controls'
REFERENCE_SHA = {
    'a164_controls.csv': '2ac69941a0ccb34b78d2b0f4b00d5a3ef3a74798f5936cc04bd5c2fa3e50cbd3',
    'a161d_combination.csv': '859102ec7151fdfe81911344f0379036e1313469442de77d452966010384b226',
}
METRICS = (*paired.METRICS, 'clean_physical_rmse')
TOTAL_F, TOTAL_B = 20 * (270 + len(ARMS) * 30), 20 * (9 + len(ARMS))
CONTROLS = dict(arms=list(ARMS), radii=method.RADII, damping=method.DAMPING, gate_ratio=method.GATE_RATIO,
                parent=A164_ARCHIVE, combo_parent=A161D_ARCHIVE)
COMPARISONS = (('K1', 'scalar'), *((arm, ref) for arm in method.CANDIDATES for ref in ('scalar', 'K1')),
               *((method.COMBO, ref) for ref in ('radius_050', 'ridge_010')))


def validate_identity(args, identity, git):
    require(args.preset == PRESET and identity['commit'] != PARENT and
            git('merge-base', PARENT, identity['commit']) == PARENT,
            'K1 step controls require the exact A164 ancestry and frozen panel')
    identity['a164_parent'] = PARENT


def read_reference(name):
    path = paired.file_id(REFERENCE_DIR / name, REFERENCE_SHA[name])['path']
    with Path(path).open(newline='') as file:
        rows = list(csv.DictReader(file))
    references = {row['case']: row for row in rows}
    require(len(references) == len(rows), 'Repeated frozen reference case')
    return references


def quality_record(reference, arm):
    return {metric: float(reference[f'{arm}_{metric}']) for metric in paired.REPLAY_LIMITS}


def configured_cells(args, manifest, presets):
    controls = read_reference('a164_controls.csv')
    combo = read_reference('a161d_combination.csv')
    cells = a162.configured_cells(args, manifest, presets)
    expected = {case['key'] for cell in cells for case in cell['cases']}
    require(set(controls) == expected and set(combo) == {case['key'] for case in cells[0]['cases']},
            'Frozen K1 reference coverage differs')
    for cell in cells:
        for case in cell['cases']:
            reference = controls[case['key']]
            require(case['image_sha256'] == reference['image_sha256'], 'A164 image SHA differs')
            case['a164_y_sha256'] = reference['observation_sha256']
            case['a164_rng'] = {key: reference[f'{key}_sha256'] for key in
                                ('initial', 'entry_cpu_rng', 'entry_cuda_rng', 'final_cpu_rng', 'final_cuda_rng')}
            case['historical_quality'] = {arm: quality_record(reference, arm) for arm in ARMS[:2]}
            if case['key'] in combo:
                old = combo[case['key']]
                case['a161d_combo_y_sha256'] = old['observation_sha256']
                case['a161d_combo_quality'] = quality_record(old, 'anchored_K1')
    return cells


def imagenet_observation(case, truth, *, op):
    payload, meta, gate = a162.imagenet_observation(case, truth, op=op)
    require(meta['y']['sha256'] == case['a164_y_sha256'], 'Frozen A164 observation SHA differs')
    return payload, meta, gate


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need at least 3 GiB for K1 step-control artifacts')
    references = {name: paired.file_id(REFERENCE_DIR / name, digest)
                  for name, digest in REFERENCE_SHA.items()}
    references['a162_inputs'] = paired.file_id(a164.REFERENCE, a164.REFERENCE_SHA256)
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(step_controls=CONTROLS, reference=references),
                          configure=configured_cells, imagenet_observer=imagenet_observation)


class StepCase(runtime.PresetCase):
    def __init__(self, cell, case, parent_prefix):
        super().__init__(cell, case, method.LEGACY_COMBO, parent_prefix)
        offset = (int(case['image_id']) + (case['task'] == 'motion_deblur')) % len(ARMS)
        self.arms = ARMS[offset:] + ARMS[:offset]

    def diagonal(self, arm):
        return super().diagonal('anchored_K1' if arm == method.COMBO else arm)

    @staticmethod
    def response_update(arm):
        return partial(method.update, arm) if arm in method.CANDIDATES[:-1] else None

    def verify_suffix(self, arm, trace, counts, observation):
        if arm == method.COMBO:
            accepted = super().verify_suffix('anchored_K1', trace, counts, observation)
            for point in trace:
                c_g, c_q = point.get('c_g'), point.get('c_q')
                point['curvature_ratio'] = c_g / c_q if c_g is not None and c_q else None
                point['proxy_gain'] = point['proxy_initial'] - point['proxy_final'] if point['eta'] else 0.
                point['eta_0'] = 1. / c_g if c_g else None
                point['eta_ratio'] = point['eta'] * c_g if c_g else 0.
                point['reason'] = point.get('fallback_reason', 'ACCEPTED')
            return accepted
        if arm in ARMS[:2]:
            return super().verify_suffix(arm, trace, counts, observation)
        p0.verify_trace(self.native_arm('scalar'), [dict(pt, status='CLOSED_SCALAR') for pt in trace],
                        self.grid, observation['effective_measurements'])
        return verify_candidate(arm, trace, counts, self.grid, self.task)


def verify_candidate(arm, trace, counts, grid, task):
    accepted = 0
    for point in trace:
        anchor, adjoint, curvature, candidate, synthesis = (point[key] for key in
                      ('anchor_H', 'gradient_Ht', 'curvature_H', 'candidate_H', 'candidate_synthesis'))
        require(0 <= synthesis <= candidate <= curvature <= adjoint == anchor <= 1, 'Invalid K1 action trace')
        if point['status'] == 'STEP_ACCEPTED':
            require(candidate == 1 and 0 < point['eta_ratio'] <= 1. + 1e-12 and
                    (arm != 'gate' or (synthesis == 1 and not point['noise_gate'] and
                                       not point['curvature_gate'])), 'Invalid accepted step')
            accepted += 1
        else:
            require(point['status'] == 'SCALAR_FALLBACK' and candidate == 0 and point['eta'] == 0. and
                    point['relative_displacement'] == 0. and point['proxy_final'] == point['scalar_proxy'],
                    'Invalid scalar fallback')
    sums = {key: sum(point[key] for point in trace) for key in
            ('anchor_H', 'gradient_Ht', 'curvature_H', 'candidate_H', 'candidate_synthesis')}
    extra_H = sums['anchor_H'] + sums['curvature_H'] + sums['candidate_H']
    extra_Ht = sums['gradient_Ht']
    extra = dict(base_H_actions=extra_H, base_adjoint_actions=extra_Ht,
                 dwt_analysis=sums['anchor_H'] + extra_Ht,
                 dwt_synthesis=sums['anchor_H'] + sums['curvature_H'] + sums['candidate_synthesis'])
    if task == 'super_resolution':
        extra.update(physical_backend_forwards=extra_H + extra_Ht, physical_vjp_attempts=extra_Ht,
                     physical_vjp_completed=extra_Ht)
    baseline = dict(counts)
    for name, cost in extra.items():
        baseline[name] -= cost
    runtime.check_budget(baseline, 1, grid, task, trace=[dict(status='CLOSED_SCALAR')])
    return accepted


def sampler_adapter(cell, case, config, parent_prefix):
    require(config['step_controls'] == CONTROLS, 'K1 step-control configuration differs')
    a162.verify_motion_provenance(case, parent_prefix)
    return StepCase(cell, case, parent_prefix)


def replay_steps(point):
    """Evaluate each policy on the same original K1 state from cached scalar/geometry."""
    c_g, c_q = point['c_g'], point['c_q']
    displacement = point['relative_displacement']
    scalar = point['scalar']
    residual_energy = scalar.get('predicted_residual')
    noise = residual_energy <= scalar['noise_energy'] if residual_energy is not None else None
    eta_fractions = dict.fromkeys(method.CANDIDATES, 0.)
    if c_g and point['eta'] > 0:
        for arm, radius in method.RADII.items():
            eta_fractions[arm] = min(1., radius / displacement) if displacement else 0.
        for arm, beta in method.DAMPING.items():
            eta_fractions[arm] = c_g / (c_g + beta * max(c_g, c_q))
        weak = c_q > 0 and c_g < method.GATE_RATIO * c_q
        eta_fractions['gate'] = 0. if noise or weak else 1.
        eta_fractions[method.COMBO] = min(eta_fractions['radius_050'], eta_fractions['ridge_010'])
    return dict(t=point['t'], eta_ratio=eta_fractions, noise_gate=noise,
                predicted_relative_proxy_gain={arm: ratio * (2. - ratio)
                                               for arm, ratio in eta_fractions.items()})


def historical_rng(row):
    pairing = row['pairing']
    observed = dict(initial=pairing['initial_noise']['sha256'])
    for phase in ('entry', 'final'):
        observed[f'{phase}_cpu_rng'] = pairing[f'{phase}_cpu_rng']['sha256']
        observed[f'{phase}_cuda_rng'] = ':'.join(state['sha256'] for state in pairing[f'{phase}_cuda_rng'])
    pinned = row['case']['a164_rng']
    same_runtime = all(row['device_environment'].get(key) == value for key, value in A164_DEVICE.items())
    matching = {key: observed[key] == pinned[key] for key in pinned}
    return dict(matches=matching, same_device_and_torch=same_runtime,
                passed=all(matching.values()) if same_runtime else matching['entry_cpu_rng'])


def finish_case(root, cell, row, adapter):
    import torch
    from utils.diag_a161_paper_table_completion import checked_observation

    start = perf_counter()
    case = row['case']
    payload = checked_observation(case)
    require(row['observation']['y']['sha256'] == case['a164_y_sha256'], 'A164 observation changed before scoring')
    op = runtime.make_operator(case, 'cpu', payload['mask'], kernel=load_kernel(cell['kernel']))
    with torch.no_grad(), paired.precision('LEGACY_IEEE'):
        for arm, output in adapter.outputs.items():
            err = (op.H(output) - payload['mean']).double()
            rmse = float(err.square().mean().sqrt())
            require(math.isfinite(rmse), 'Nonfinite clean physical RMSE')
            row['arms'][arm]['metrics']['clean_physical_rmse'] = rmse
    row['same_state_replay'] = [replay_steps(point) for point in adapter.traces['K1']]
    row['offline_scoring'] = dict(H=len(adapter.outputs), seconds=perf_counter() - start,
                                  same_state_additional_operator_calls=0)
    a162.finish_case(root, cell, row, adapter, arms=ARMS)
    row['a161d_combo_replay'] = None
    if case.get('a161d_combo_y_sha256') == case['a164_y_sha256']:
        row['a161d_combo_replay'] = paired.replay(row['arms'][method.COMBO]['metrics'], case['a161d_combo_quality'])
    row['historical_reference'] = dict(archive_commit=A164_ARCHIVE, execution_commit=PARENT,
                                       combo_archive_commit=A161D_ARCHIVE, inherited_assets=cell['reference'])
    row['replay_scope'] = 'A164 per-image scalar/K1 control replay and A161d combination on compatible SR observations'
    row['a164_rng_replay'] = historical_rng(row)
    row['phase'] = 'historical_replay'
    paired.save(root / 'cases' / case['key'] / 'run.json', row)
    require(row['a164_rng_replay']['passed'] and all(record['passed'] for record in row['historical_replay'].values()),
            'A164 control/RNG replay failed')
    require(row['a161d_combo_replay'] is None or row['a161d_combo_replay']['passed'],
            'A161d combination replay failed for a compatible observation')
    row['phase'] = 'complete'


def verify_budget(rows, total):
    require(tuple((row['case']['task'], row['case']['image_id']) for row in rows) ==
            tuple((task, image) for _, task in PRESETS[PRESET] for image in IMAGES)
            and total['forwards'] == total['forward_attempts'] == TOTAL_F
            and total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == TOTAL_B
            and total['input_vjp_attempts'] == total['input_jvp_attempts'] == 0, 'K1 panel/denoiser ledger differs')
    for row in rows:
        sr = row['case']['task'] == 'super_resolution'
        require(set(row['counts']) == set(PHASES), 'Missing phase cost')
        for arm in PHASES:
            count = row['counts'][arm]
            replays = count['forwards'] - count['optimizer_backward_completed'] if sr else 0
            backend = (count['base_H_actions'] + count['physical_vjp_attempts'] + replays) if sr else 0
            require((count['resizer_backward_replays'], count['physical_backend_forwards']) == (replays, backend),
                    'K1 Resizer ledger differs')
            if arm in method.CANDIDATES:
                require(count['base_H_actions'] <= 181 and count['base_adjoint_actions'] <= 60,
                        'K1 physical action budget exceeded')


def compare(members, arm, reference):
    import numpy as np

    result = paired.paired(members, arm, reference)
    metric = 'clean_physical_rmse'
    deltas = np.array([row['metrics'][arm][metric] - row['metrics'][reference][metric] for row in members])
    index = int(deltas.argmax())
    draws = np.random.default_rng(161).integers(len(members), size=(10000, len(members)))
    result[metric] = dict(mean_delta=float(deltas.mean()), wins=int((deltas < 0).sum()),
                          ties=int((deltas == 0).sum()), losses=int((deltas > 0).sum()),
                          worst=dict(image=members[index]['image'], delta=float(deltas[index])),
                          interval_95=np.quantile(deltas[draws].mean(axis=1), [.025, .975]).tolist())
    return result


def passes(task, pairs, arm):
    delta = pairs[f'{arm}_minus_scalar']
    gain = pairs['K1_minus_scalar']['psnr']['mean_delta']
    if task == 'motion_deblur' and gain <= 0:
        return None
    if delta['ssim']['mean_delta'] < 0 or delta['lpips']['mean_delta'] > 0:
        return False
    psnr = delta['psnr']
    if task == 'super_resolution':
        return psnr['mean_delta'] >= .10 and psnr['wins'] >= 8
    return psnr['mean_delta'] >= .90 * gain


def summarize(root, status, rows, config):
    complete = [row for row in rows if row['status'] == 'complete']
    is_complete = status['status'] == 'complete'
    report = dict(status, completed_cases=len(complete), planned_cases=20, study_identity=config,
                  configured_per_method=dict(forwards=300, optimizer_backwards=10),
                  configured_totals=dict(forwards=TOTAL_F, optimizer_backwards=TOTAL_B),
                  sampled_totals={key: sum(count.get(key, 0) for row in rows
                                           for count in row.get('counts', {}).values())
                                  for key in a162.COUNTS},
                  offline_scoring_H=sum(row['offline_scoring']['H'] for row in complete),
                  offline_scoring_seconds=sum(row['offline_scoring']['seconds'] for row in complete),
                  costs_are_lower_bounds=not is_complete, groups={},
                  failed_cases=[dict(case=row['case'], phase=row.get('phase'), counts=row.get('counts', {}))
                                for row in rows if row['status'] != 'complete'])
    totals = report['sampled_totals']
    lines = [f'K1 step controls | {status["status"]} | {len(complete)}/20 cases',
             f'Actual denoiser {totals["forwards"]}/{TOTAL_F}; optimizer backward '
             f'{totals["optimizer_backward_completed"]}/{TOTAL_B}']
    if 'error' in status:
        lines.append(status['error'])
    for _, task in PRESETS[PRESET]:
        members = [row for row in complete if row['group'] == f'imagenet_{task}']
        if not members:
            continue
        pairs = {f'{arm}_minus_{ref}': compare(members, arm, ref) for arm, ref in COMPARISONS}
        verdicts = {arm: passes(task, pairs, arm) if is_complete else None for arm in method.CANDIDATES}
        counts = {phase: {key: sum(row['counts'][phase][key] for row in members)
                          for key in a162.COUNTS} for phase in PHASES}
        quality = {arm: {metric: mean(row['metrics'][arm][metric] for row in members)
                         for metric in METRICS} for arm in ARMS}
        timing = {arm: median((row['seconds']['prefix'] + row['seconds'][arm]) /
                              (row['seconds']['prefix'] + row['seconds']['scalar']) for row in members)
                  for arm in ARMS}
        traces = {}
        for arm in method.CANDIDATES:
            points = [point for row in members for point in row['traces'][arm]]
            traces[arm] = dict(reasons=dict(Counter(point['reason'] for point in points)),
                               radius_hits=sum(bool(point.get('radius_hit')) for point in points),
                               median_eta_ratio=median(point['eta_ratio'] for point in points))
        report['groups'][task] = dict(pairs=len(members), quality=quality, paired=pairs, verdicts=verdicts,
                                      summed_phase_counts=counts, median_time_ratio=timing, trace_summary=traces)
        lines.append(f'{task} | {len(members)}/10')
        for arm in ARMS:
            gain = pairs[f'{arm}_minus_scalar']['psnr'] if arm != 'scalar' else None
            values = ' / '.join(f'{quality[arm][metric]:.5f}' for metric in a162.QUALITY)
            detail = (f' | ΔPSNR {gain["mean_delta"]:+.4f}, {gain["wins"]}/{len(members)} wins'
                      if gain else '')
            lines.append(f'  {arm}: {values}{detail} | {timing[arm]:.3f}x | pass={verdicts.get(arm)}')
    groups = report['groups']
    joint = [arm for arm in method.CANDIDATES if is_complete and all(
        groups[task]['verdicts'][arm] is True for _, task in PRESETS[PRESET])]
    report['joint_candidates'] = joint
    report['selected_candidate'] = max(joint, key=lambda arm: (
        groups['super_resolution']['paired'][f'{arm}_minus_scalar']['psnr']['mean_delta'],
        groups['motion_deblur']['paired'][f'{arm}_minus_scalar']['psnr']['mean_delta'],
        -sum(groups[task]['median_time_ratio'][arm] for _, task in PRESETS[PRESET]))) if joint else None
    lines.append(f'Joint candidates: {", ".join(joint) or "none"}')
    lines.append(f'Selected for independent holdout: {report["selected_candidate"] or "none"}')
    paired.save(root / 'summary.json', report)
    (root / 'SUMMARY.txt').write_text('\n'.join(lines) + '\n')
    with (root / 'same_state_replay.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('case', 't', 'noise_gate', *[f'{arm}_eta_ratio' for arm in method.CANDIDATES],
                         *[f'{arm}_predicted_relative_proxy_gain' for arm in method.CANDIDATES]))
        for row in complete:
            for point in row['same_state_replay']:
                writer.writerow([row['case'], point['t'], point['noise_gate'],
                                 *point['eta_ratio'].values(), *point['predicted_relative_proxy_gain'].values()])
    a162.write_csv(root, complete, arms=ARMS, phases=PHASES, comparisons=COMPARISONS)
    with (root / 'clean_physical_rmse.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('case', *ARMS))
        writer.writerows([row['case'], *(row['metrics'][arm]['clean_physical_rmse'] for arm in ARMS)]
                         for row in complete)
