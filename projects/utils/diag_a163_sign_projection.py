"""Route C on the frozen A162 two-cell ImageNet panel."""
import math
import shutil
from statistics import median

from utils import a163_sign_projection as method
from utils import diag_a162_anchored_subband as a162

PARENT = 'c5d59448315d161f0ad01685989aec03d4a36b6b'
ANCESTOR = '638eb6262aeb3a992d431f02f2ac83df8877df37'
PRESET, PRESETS, IMAGES = a162.PRESET, a162.PRESETS, a162.IMAGES
ARMS = ('scalar', 'K1', 'route_c')
PHASES = ('prefix', *ARMS)
CARD = a162.PROJECTS/'experiment_cards/A163_imagenet_sign_projection_v2.md'
REFERENCE = a162.REFERENCE
REFERENCE_SHA256 = 'fc7913075b1e40ec13eb1413c9a05a5975adfa5d1eac5110c297b825d18e6e2f'
CONTROLS = dict(arms=list(ARMS), eta='original_K1_secant', step='orthant_projection_then_segment_minimum',
                proxy_gate='strict_FP64_energy_descent_vs_coefficient_anchor_and_exact_scalar_image')
require, paired, runtime, p0 = a162.require, a162.paired, a162.runtime, a162.p0
load_kernel, operator_ledger = a162.load_kernel, a162.operator_ledger
imagenet_artifacts, gate_summary, summary_row = a162.imagenet_artifacts, a162.gate_summary, a162.summary_row


def validate_identity(args, identity, git):
    require(args.preset == PRESET and identity['commit'] != PARENT and
            git('merge-base', PARENT, identity['commit']) == PARENT and
            git('merge-base', ANCESTOR, PARENT) == ANCESTOR,
            'A163 requires the frozen SR/motion panel and the reviewed A162/A161 ancestry')
    identity.update(a162_parent=PARENT, a161_depth_parent=ANCESTOR)


def prepare(args, root, gates, execution, identity):
    require(shutil.disk_usage(root).free >= 3 * 1024**3, 'Need at least 3 GiB for A163 artifacts')
    paired.prepare_paired(args, root, gates, execution, identity, PRESETS, CARD,
                          dict(route_c=CONTROLS, reference=paired.file_id(REFERENCE, REFERENCE_SHA256)),
                          configure=a162.configured_cells, imagenet_observer=a162.imagenet_observation)


class ProjectedCase(runtime.PresetCase):
    def __init__(self, cell, case, parent_prefix):
        super().__init__(cell, case, None, parent_prefix)
        offset = (int(case['image_id']) + (case['task'] == 'motion_deblur')) % len(ARMS)
        self.arms = ARMS[offset:] + ARMS[:offset]

    def response_update(self, arm):
        return method.update if arm == 'route_c' else None

    def verify_suffix(self, arm, trace, counts, observation):
        if arm != 'route_c':
            return super().verify_suffix(arm, trace, counts, observation)
        p0.verify_trace(self.native_arm('scalar'), [dict(pt, status='CLOSED_SCALAR') for pt in trace],
                        self.grid, observation['effective_measurements'])
        accepted = 0
        for pt in trace:
            output = pt['output_sign']
            require(not output['reversals'] and not output['outside_support'], 'Route C output outside frozen orthant')
            require(pt['scalar_check_H'] == 1 and 0 <= pt['candidate_H'] <= pt['candidate_synthesis'] <=
                    pt['projected_H'] <= pt['curvature_H'] <= 1, 'Route C probe ledger differs')
            if pt['status'] == 'ROUTE_C_ACCEPTED':
                require(pt['candidate_H'] == 1 and 0 < pt['alpha'] <= 1 and pt['eta'] > 0 and
                        pt['proxy_final'] < min(pt['proxy_initial'], pt['scalar_proxy']) and
                        pt['predicted_gain'] > 0 and pt['displacement_norm'] > 0 and
                        not pt['projection_sign']['reversals'] and not pt['projection_sign']['outside_support'],
                        'Route C acceptance evidence differs')
                accepted += 1
            else:
                require(pt['status'] == 'SCALAR_FALLBACK' and pt['alpha'] == pt['displacement_norm'] == 0 and
                        pt['proxy_final'] == pt['scalar_proxy'], 'Route C fallback differs from exact scalar')
        verify_route_ledger(trace, counts, self.grid, self.task)
        return accepted


def verify_route_ledger(trace, counts, grid, task):
    n = len(grid)
    net_h = sum(pt['scalar_check_H'] + pt['curvature_H'] + pt['projected_H'] + pt['candidate_H'] for pt in trace)
    net_synthesis = n + sum(pt['curvature_H'] + pt['projected_H'] + pt['candidate_synthesis'] for pt in trace)
    changes = dict(base_H_actions=net_h, base_adjoint_actions=n, dwt_analysis=2*n, dwt_synthesis=net_synthesis)
    if task == 'super_resolution':
        changes.update(physical_backend_forwards=net_h+n, physical_vjp_attempts=n, physical_vjp_completed=n)
    baseline = dict(counts)
    for key, increment in changes.items():
        baseline[key] -= increment
    runtime.check_budget(baseline, 1, grid, task, trace=[dict(status='CLOSED_SCALAR')])


def sampler_adapter(cell, case, config, parent_prefix):
    require(config['route_c'] == CONTROLS, 'Frozen Route C controls differ')
    a162.verify_motion_provenance(case, parent_prefix)
    return ProjectedCase(cell, case, parent_prefix)


def finish_case(root, cell, row, adapter):
    a162.finish_case(root, cell, row, adapter, arms=ARMS)


def verify_budget(rows, total):
    a162.verify_panel_budget(rows, total, PHASES, 'A163')


def screen(task, pairs, old_gain, history_passed, active, timing_ratio):
    if not history_passed:
        return dict(verdict='historical_replay_differs', flags=['historical_replay_differs'],
                    k1_unconfirmed_metrics=None)

    gain = pairs['route_c_minus_scalar']
    control = pairs['K1_minus_scalar']
    motion = task == 'motion_deblur'
    psnr, ssim, lpips = (gain[metric] for metric in a162.QUALITY)
    if motion:
        directions = {'psnr': 1, 'ssim': 1, 'lpips': -1}
        unconfirmed = [metric for metric, sign in directions.items()
                       if sign * control[metric]['mean_delta'] <= 0]
        meets_target = all(sign * gain[metric]['mean_delta'] >= .9 * max(
            0., sign * old_gain[metric], sign * control[metric]['mean_delta'])
            for metric, sign in directions.items())
        control_flag = 'K1_gain_unconfirmed'
    else:
        unconfirmed = ['psnr'] if control['psnr']['mean_delta'] >= 0 else []
        meets_target = psnr['mean_delta'] >= .10
        control_flag = 'K1_SR_degradation_unconfirmed'

    worst_case_regression = (psnr['worst']['delta'] < -.25 or ssim['worst']['delta'] < -.02 or
                             lpips['worst']['delta'] > .03)
    regression = (worst_case_regression or psnr['mean_delta'] < -.05 or
                  ssim['mean_delta'] < -.002 or lpips['mean_delta'] > .003)
    passes_quality = (meets_target and not worst_case_regression and psnr['wins'] >= 7 and
                      ssim['mean_delta'] >= 0 and lpips['mean_delta'] <= 0)
    flags = [flag for applies, flag in (
        (not active, 'scalar_equivalent'),
        (timing_ratio > 1.10, 'overhead_exceeds_gate'),
        (regression, 'regression'),
        (unconfirmed, control_flag),
        (not passes_quality and not regression, 'below_screen'),
    ) if applies]
    return dict(verdict=flags[0] if flags else 'candidate', flags=flags, k1_unconfirmed_metrics=unconfirmed)


def trace_summary(points):
    def signs(key):
        values = [pt[key] for pt in points if pt[key] is not None]
        sums = {field: sum(value[field] for value in values) for field in
                ('support', 'reversals', 'energy', 'reversed_energy', 'outside_support')}
        return dict(points=len(values), **sums,
                    reversal_fraction=sums['reversals'] / sums['support'] if sums['support'] else None,
                    reversed_energy_fraction=sums['reversed_energy'] / sums['energy'] if sums['energy'] else None)

    stats = {}
    for key in ('eta', 'alpha', 'relative_displacement', 'displacement_norm', 'predicted_gain'):
        values = [pt[key] for pt in points if pt.get(key) is not None and math.isfinite(pt[key])]
        stats[key] = dict(points=len(values), min_median_max=[min(values), median(values), max(values)] if values else None)
    return dict(points=len(points), original=signs('original_sign'), projection=signs('projection_sign'),
                output=signs('output_sign'), descriptives=stats,
                probe_H={key: sum(pt[key] for pt in points) for key in
                         ('curvature_H', 'projected_H', 'candidate_H', 'scalar_check_H')})


def summarize(root, status, rows, config):
    a162.summarize_panel(root, status, rows, config, title='A163', candidate='route_c',
                        screen_cell=screen, trace_summary=trace_summary)
