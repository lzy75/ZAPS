"""A100 frozen equal-response solver, transferred to A164's ImageNet SR4 panel."""
from contextlib import contextmanager
import csv
from functools import partial
import math
from pathlib import Path
import shutil
from statistics import mean, median
from unittest.mock import patch

from utils import a100_imagenet_runtime as method
from utils import diag_a164_alpha_diag as a164

PARENT = '540bfeeeda8595b5708f6f1c8e7d84f303d12c1b'
ARCHIVE = '35e0f9176cc1c6050806b23c245d9def4765c8df'
a162 = a164.a162
PRESET = 'imagenet-sr'
PRESETS = {PRESET: (('imagenet', 'super_resolution'),)}
IMAGES = a164.IMAGES
require, paired, runtime, p0 = a164.require, a164.paired, a164.runtime, a164.p0
load_kernel, operator_ledger = a164.load_kernel, a164.operator_ledger
imagenet_artifacts, summary_row = a164.imagenet_artifacts, a164.summary_row
ARMS = ('scalar', *method.a100.ARMS)
PHASES = ('prefix', *ARMS)
RAY, DIAG = method.a100.ARMS
PAIRS = ((RAY, 'scalar'), (DIAG, 'scalar'), (DIAG, RAY))
CARD = a162.PROJECTS / 'experiment_cards/a100_imagenet_equal_response_v1.md'
REFERENCE = a162.PROJECTS / 'reports/20261214_a100_imagenet/a164_sr_scalar.csv'
REFERENCE_SHA = '5aa7d9f8bd0c99971eaac9d02e9cd7093e0ac7456c036782bc26d750e01a3393'
TOTAL_F, TOTAL_B, TOTAL_AD = 6500, 100, 580
CONTROLS = dict(arms=list(ARMS), a164_archive=ARCHIVE, true_forwards=445, true_derivatives=29)
AUDIT_COUNTS = ('audited_response_grad_attempts', 'audited_response_grad_completed',
                'audited_response_jvp_attempts', 'audited_response_jvp_completed',
                'checkpoint_nested_grad_attempts', 'checkpoint_nested_grad_completed',
                'terminal_operator_vjp_attempts', 'terminal_operator_jvp_attempts')


def validate_identity(args, identity, git):
    require(args.preset == PRESET and identity['commit'] != PARENT and
            git('merge-base', PARENT, identity['commit']) == PARENT, 'A164 ancestry or SR-only preset differs')
    identity['a164_parent'] = PARENT


def configured_cells(args, manifest, presets):
    reference = paired.file_id(REFERENCE, REFERENCE_SHA)
    with Path(reference['path']).open(newline='') as file:
        rows = list(csv.DictReader(file))
    cells = a162.configured_cells(args, manifest, presets)
    indexed = {row['case']: row for row in rows}
    cases = cells[0]['cases']
    require(len(cells) == 1 and len(rows) == len(indexed) == 10 and set(indexed) == {c['key'] for c in cases},
            'A164 SR4 scalar archive coverage differs')
    for case in cases:
        frozen = indexed[case['key']]
        require(frozen['image_sha256'] == case['image_sha256'] and
                frozen['observation_sha256'] == case['historical_y_sha256'], 'A164 SR4 fingerprints differ')
        case['historical_quality'] = {'scalar': {m: float(frozen[f'scalar_{m}']) for m in paired.REPLAY_LIMITS}}
    return cells


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need 3 GiB for A100 ImageNet artifacts')
    reference = dict(A164=paired.file_id(REFERENCE, REFERENCE_SHA),
                     frozen_assets=paired.file_id(a164.REFERENCE, a164.REFERENCE_SHA256))
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(a100_imagenet=CONTROLS, reference=reference),
                          configure=configured_cells, imagenet_observer=a162.imagenet_observation)


@contextmanager
def target_model(model, config, gates, root):
    from utils.historical_ffhq_runtime import precision

    source = config['model_library']['guided_diffusion.nn']
    paired.file_id(source['path'], source['sha256'])
    probe = gates['a100_true_checkpoint'] = dict(status='running', source=source)
    try:
        scope = method.guided_checkpoint_scope(source['path'], model.model)
        # Same direct forward-AD checkpoint bypass and same original A100 arithmetic.
        with patch.object(method.response, 'forward_ad_checkpoint_scope', scope):
            with precision('LEGACY_IEEE'):
                details = method.response.checkpoint_probe(model, config['cells'][0]['cases'][0]['grid'][16], probe)
            require(all(math.isfinite(details[key]) for key in
                        ('primal_relative_error', 'adjoint_relative_error')),
                    'Nonfinite A100 checkpoint parity evidence')
            probe.update(details, status='passed')
            paired.save(root / 'gate.json', gates)
            yield
    except BaseException as error:
        if probe['status'] != 'passed':
            probe.update(status='failed', error=repr(error))
        raise
    finally:
        paired.save(root / 'gate.json', gates)


class A100ImageNetCase(runtime.PresetCase):
    def __init__(self, cell, case, parent_prefix):
        super().__init__(cell, case, None, parent_prefix)
        offset = int(case['image_id']) % len(ARMS)
        self.arms = ARMS[offset:] + ARMS[:offset]

    @staticmethod
    def native_arm(_arm):
        return runtime.PresetCase.native_arm('scalar')

    @staticmethod
    def diagonal(_arm):
        return None

    @staticmethod
    def response_plan(arm):
        if arm == 'scalar':
            return None
        require(arm in method.a100.ARMS, 'Unknown ImageNet A100 arm')
        return partial(method.run_suffix, arm), method.SUFFIX_F, 0

    def verify_suffix(self, arm, trace, counts, observation):
        if arm == 'scalar':
            return super().verify_suffix(arm, trace, counts, observation)
        scalar_trace = [dict(point, status='CLOSED_SCALAR',
                             scalar={k: v for k, v in point['scalar'].items() if k != 'status'})
                        for point in trace]
        p0.verify_trace(self.native_arm(arm), scalar_trace, self.grid, observation['effective_measurements'])
        actual = []
        kind = 'native_ray' if arm == RAY else 'full_wavelet_coefficients'
        for point in trace:
            next_t = point['next_t']
            actual.append(point['t'])
            if next_t >= 0:
                actual.extend([next_t] * 5)
            solve = point['response_update']
            trials = point['solver_trials']
            accepted = next((i for i, trial in enumerate(trials) if trial['accepted']), None)
            chosen = trials[accepted]['new_value'] if accepted is not None else solve['initial_value']
            require(math.isfinite(solve['initial_value']) and
                    all(math.isfinite(trial[key]) for trial in trials for key in
                        ('eta', 'effective_eta', 'old_value', 'new_value', 'predicted_gain',
                         'actual_gain', 'gradient_norm')) and
                    all(trial['agreement'] is None or math.isfinite(trial['agreement']) for trial in trials),
                    'Nonfinite A100 solver telemetry')
            require(point['NN_calls_this_step'] == (6 if next_t >= 0 else 1) and
                    len(trials) == 2 and point['parameterization'] == kind and
                    solve['accepted_trial'] == accepted and solve['final_value'] == chosen and
                    math.isfinite(chosen) and chosen <= solve['initial_value'], 'A100 trial/parameterization differs')
        require(counts['calls'] == actual, 'A100 native/lookahead grid differs')
        expected = dict(forwards=175, forward_attempts=175, optimizer_backward_attempts=0,
                        optimizer_backward_completed=0, input_vjp_attempts=29, input_vjp_completed=29,
                        input_jvp_attempts=29, input_jvp_completed=29,
                        response_base_forward_attempts=29, solver_vjp_forward_attempts=29,
                        solver_jvp_forward_attempts=29, solver_value_attempts=58, terminal_value_attempts=2,
                        terminal_operator_vjp_attempts=1, terminal_operator_vjp_completed=1,
                        terminal_operator_jvp_attempts=1, terminal_operator_jvp_completed=1,
                        audited_response_grad_attempts=30, audited_response_grad_completed=30,
                        audited_response_jvp_attempts=29, audited_response_jvp_completed=29,
                        base_H_actions=240, base_adjoint_actions=30, native_mapping_actions=0,
                        physical_vjp_attempts=30, physical_vjp_completed=30,
                        physical_backend_forwards=270, resizer_backward_replays=0,
                        dwt_analysis=60 if arm == RAY else 90,
                        dwt_synthesis=30 if arm == RAY else 209)
        require(all(counts.get(k) == v for k, v in expected.items()),
                f'A100 suffix ledger differs: {[(k, counts.get(k), v) for k, v in expected.items() if counts.get(k) != v]}')
        require(counts.get('checkpoint_nested_grad_attempts', 0) == counts.get('checkpoint_nested_grad_completed', 0),
                'Checkpoint nested gradient ledger differs')
        return sum(point['response_update']['accepted_trial'] is not None for point in trace)


def sampler_adapter(cell, case, config, parent_prefix):
    require(config['a100_imagenet'] == CONTROLS, 'A100 solver configuration changed')
    return A100ImageNetCase(cell, case, parent_prefix)


def finish_case(root, cell, row, adapter):
    a162.finish_case(root, cell, row, adapter, arms=ARMS)
    row['historical_reference'] = dict(archive_commit=ARCHIVE, execution_commit=PARENT)
    row['phase'] = 'historical_replay'
    paired.save(root / 'cases' / row['case']['key'] / 'run.json', row)
    require(row['historical_replay']['scalar']['passed'], 'A164 per-image scalar replay failed')
    row['phase'] = 'complete'


def verify_budget(rows, total):
    require(tuple((row['case']['task'], row['case']['image_id']) for row in rows) ==
            tuple(('super_resolution', image) for image in IMAGES), 'A164 SR4 panel identity or coverage differs')
    require(total['forwards'] == total['forward_attempts'] == TOTAL_F and
            total['optimizer_backward_attempts'] == total['optimizer_backward_completed'] == TOTAL_B and
            total['input_vjp_attempts'] == total['input_jvp_attempts'] == TOTAL_AD, 'Actual A100 panel ledger differs')
    for row in rows:
        ray, diagonal = (row['counts'][arm] for arm in method.a100.ARMS)
        require(ray.get('checkpoint_nested_grad_completed', 0) ==
                diagonal.get('checkpoint_nested_grad_completed', 0),
                'A100 checkpoint recomputation count differs between the paired true arms')


def gate_summary(gates):
    return dict(a164.gate_summary(gates), true_checkpoint=gates.get('a100_true_checkpoint'))


def passes(comparison):
    delta = {name: values['mean_delta'] for name, values in comparison.items()}
    return comparison['psnr']['wins'] >= 8 and delta['psnr'] >= .10 and delta['ssim'] >= 0 and delta['lpips'] <= 0


def summarize(root, status, rows, config):
    completed = [row for row in rows if row['status'] == 'complete']
    complete = status['status'] == 'complete'
    totals = {key: sum(c.get(key, 0) for row in rows for c in row.get('counts', {}).values())
              for key in (*a162.COUNTS, *AUDIT_COUNTS)}
    result = dict(status, completed_cases=len(completed), planned_cases=10,
                  configured_totals=dict(forwards=TOTAL_F, optimizer_backwards=TOTAL_B,
                                         input_vjp=TOTAL_AD, input_jvp=TOTAL_AD),
                  sampling_totals=totals, reference=config.get('reference'), code=config.get('code'),
                  costs_are_lower_bounds=not complete,
                  failed_cases=[dict(case=row['case'], phase=row.get('phase'), counts=row.get('counts', {}))
                                for row in rows if row['status'] != 'complete'])
    lines = [f'A100 ImageNet SR4 | {status["status"]} | {len(completed)}/10',
             f'Denoiser {totals["forwards"]}/{TOTAL_F}; optimizer backward {totals["optimizer_backward_completed"]}/{TOTAL_B}; '
             f'input VJP/JVP {totals["input_vjp_attempts"]}/{totals["input_jvp_attempts"]}']
    if 'error' in status:
        lines.append(status['error'])
    contrasts = {}
    if completed:
        result['phase_counts'] = {phase: {
            key: sum(row['counts'][phase].get(key, 0) for row in completed)
            for key in (*a162.COUNTS, *AUDIT_COUNTS)} for phase in PHASES}
        for arm in ARMS:
            metrics = {m: mean(row['metrics'][arm][m] for row in completed) for m in paired.METRICS}
            suffix = median(row['seconds'][arm] for row in completed)
            suffix_mean = mean(row['seconds'][arm] for row in completed)
            equivalent = median(row['seconds']['prefix'] + row['seconds'][arm] for row in completed)
            ratio = median((row['seconds']['prefix'] + row['seconds'][arm]) /
                           (row['seconds']['prefix'] + row['seconds']['scalar']) for row in completed)
            suffix_ratio = median(row['seconds'][arm] / row['seconds']['scalar'] for row in completed)
            result.setdefault('arms', {})[arm] = dict(metrics=metrics, mean_suffix_seconds=suffix_mean,
                median_suffix_seconds=suffix,
                median_equivalent_seconds=equivalent, median_paired_full_clock_ratio=ratio,
                median_paired_suffix_ratio=suffix_ratio,
                timing_status=[row.get('timing_status') for row in completed])
            triplet = ' / '.join(f'{metrics[m]:.6f}' for m in a162.QUALITY)
            lines.append(f'  {arm}: {triplet} | equivalent {equivalent:.2f}s ({ratio:.3f}x) '
                         f'| suffix {suffix:.2f}s ({suffix_ratio:.3f}x)')
        for candidate, reference in PAIRS:
            compare = paired.paired(completed, candidate, reference)
            name = f'{candidate}_minus_{reference}'
            contrasts[name] = compare
            lines.append(f'  {name}: ΔPSNR {compare["psnr"]["mean_delta"]:+.4f}, '
                         f'{compare["psnr"]["wins"]}/{len(completed)} wins')
    result['contrasts'] = contrasts
    result['joint_candidate'] = complete and all(passes(contrasts[f'{DIAG}_minus_{reference}'])
                                                for reference in ('scalar', RAY))
    lines.append(f'Joint candidate for independent holdout: {result["joint_candidate"]}')
    paired.save(root / 'summary.json', result)
    (root / 'SUMMARY.txt').write_text('\n'.join(lines) + '\n')
    a162.write_csv(root, completed, arms=ARMS, phases=PHASES, comparisons=PAIRS)
    with (root / 'timing_per_image.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(('case', 'arm', 'prefix_seconds', 'suffix_seconds', 'equivalent_seconds',
                         'suffix_ratio_vs_scalar', 'equivalent_ratio_vs_scalar', 'timing_status'))
        for row in completed:
            prefix = row['seconds']['prefix']
            scalar = row['seconds']['scalar']
            for arm in ARMS:
                suffix = row['seconds'][arm]
                writer.writerow((row['case'], arm, prefix, suffix, prefix + suffix,
                                 suffix / scalar, (prefix + suffix) / (prefix + scalar), row.get('timing_status')))
