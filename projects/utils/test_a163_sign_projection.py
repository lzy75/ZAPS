"""CPU geometry, physical accounting and paired host regressions for Route C."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from modules.diffusion_model import ImageNetDiffusionModel
from modules.wavelet import OrthogonalDWT2D
from utils import a161_imagenet as p0
from utils import a163_sign_projection as method
from utils import diag_a161_paper_table_completion as runner
from utils import diag_a163_sign_projection as driver
from utils import equal_nfe_feedback_runtime as original
from utils import shared_prefix_feedback_runtime as native
from utils.diag_a162_operator_gram import kernel_array
from utils.test_a161_scalar_anchor import harness
from utils import test_a162_anchored_subband as a162_tests
from utils.test_a162_anchored_subband import controls


class LinearOperator:
    def __init__(self, matrix):
        self.matrix = torch.tensor(matrix, dtype=torch.float32)

    def H(self, image):
        return self.matrix @ image

    def transpose(self, residual):
        return self.matrix.T @ residual


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def metric_step(self, op, direction, residual, clean=None):
        q = torch.tensor(direction, dtype=torch.float32, requires_grad=True)
        r = torch.tensor(residual, dtype=q.dtype)
        clean = torch.zeros_like(q) if clean is None else torch.full_like(q, clean)
        zaps = SimpleNamespace(device='cpu', dwt=SimpleNamespace(analysis=lambda x: x, synthesis=lambda x: x))
        args = (zaps, op, clean, q, r, torch.tensor(1.), .05)
        out, row, counts = method.update(*args, controls(), clean_response=op.H(clean))
        return out, row, counts, args

    def test_zero_scalar_nonzero_orthant_partial_and_empty_support(self):
        op = LinearOperator(torch.eye(3).tolist())
        out, row, _, args = self.metric_step(op, [1, -1, 0], [-3, -2, 100])
        self.assertEqual(row['scalar']['gamma'], 0.)
        self.assertEqual((row['status'], row['alpha'], row['relative_displacement']), ('ROUTE_C_ACCEPTED', 1., None))
        self.assertEqual((row['original_sign']['reversals'], row['original_sign']['support']), (1, 2))
        self.assertEqual(row['original_sign']['reversed_energy_fraction'],
                         row['original_sign']['reversed_energy'] / row['original_sign']['energy'])
        self.assertEqual(out[0], 0.)
        self.assertLess(out[1], -1.99)
        self.assertEqual(out[2], 0.)
        out.sum().backward()
        self.assertTrue(torch.equal(args[3].grad, torch.zeros(3)))

        for q, r, why in (([0, 0, 0], [1, 2, 3], 'ZERO_PROXY_GRADIENT'),
                          ([1, -1, 0], [-1, 1, 10], 'ZERO_PROJECTED_DIRECTION')):
            out, row, _, args = self.metric_step(op, q, r)
            self.assertEqual(row['reason'], why)
            self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))
            self.assertEqual(row['projected_H'], 0)
            out.sum().backward()
            self.assertTrue(torch.equal(args[3].grad, torch.zeros(3)))

    def test_quadratic_matches_original_eta_and_minimizes_segment(self):
        # Deterministic matrices cover both an interior solution and the endpoint.
        generator = torch.Generator().manual_seed(163)
        steps = []
        for _ in range(30):
            matrix, q, r = (torch.randn(shape, generator=generator) for shape in ((3, 4), (4,), (3,)))
            op = LinearOperator(matrix.tolist())
            out, row, _, args = self.metric_step(op, q.tolist(), r.tolist())
            _, direct, _ = original.diagonal_update(*args, controls())
            self.assertEqual(row['scalar'], direct['scalar'])
            self.assertEqual(row['proxy_initial'], direct['proxy_initial'])
            if not row['eta']:
                continue
            self.assertEqual(row['eta'], direct['eta'])
            if row['status'] != 'ROUTE_C_ACCEPTED':
                continue
            p0_coeff = q * row['scalar']['gamma']
            error = op.H(p0_coeff).double() - row['scalar']['weight'] * r.double()
            gradient = op.transpose(error.float())
            unrestricted = p0_coeff - row['eta'] * gradient
            projected = torch.where(q > 0, unrestricted.clamp_min(0), unrestricted.clamp_max(0))
            difference = projected.double() - p0_coeff.double()
            response = op.H(difference.float()).double()
            step = row['alpha']
            expected = ((1-step)*p0_coeff.double() + step*projected.double()).float()
            self.assertTrue(torch.equal(out, expected))
            slope = float(error @ response)
            curvature = float(response @ response)
            self.assertAlmostEqual(step, min(1., -slope / curvature), delta=4*torch.finfo(torch.float64).eps)
            costs = .5 * (error + torch.linspace(0, 1, 65, dtype=torch.float64)[:, None] * response).square().sum(dim=1)
            self.assertLessEqual(float(.5 * (error+step*response).square().sum()), float(costs.min())+1e-13)
            out.sum().backward()
            self.assertTrue(torch.equal(args[3].grad, torch.full((4,), row['scalar']['gamma'])))
            steps.append(step)
        self.assertTrue(any(0. < step < 1. for step in steps))
        self.assertIn(1., steps)

    def test_exact_fallback_on_probe_rejections_and_hard_input_or_operator_failure(self):
        for call, response, reason in ((6, [0., 0.], 'ZERO_PROJECTED_RESPONSE'),
                                       (6, [0., float('nan')], 'NONFINITE_PROJECTED_RESPONSE'),
                                       (6, [0., -1.], 'NON_DESCENT_DIRECTION'),
                                       (7, [0., float('nan')], 'NONFINITE_CANDIDATE_PROXY')):
            op = LinearOperator([[1., 0.], [0., 1.]])
            h = op.H
            # H(clean), H(q), H(p0), H(scalar), H(g), H(d).
            calls = []

            def substitute(image):
                calls.append(image)
                return torch.tensor(response) if len(calls) == call else h(image)

            with patch.object(op, 'H', side_effect=substitute):
                out, row, _, args = self.metric_step(op, [1, 1], [-1, 3])
            self.assertEqual(row['reason'], reason)
            self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))
            out.sum().backward()
            self.assertTrue(torch.equal(args[3].grad, torch.full((2,), row['scalar']['gamma'])))

        op = LinearOperator([[1., 0.], [0., 1.]])
        with self.assertRaisesRegex(ValueError, 'Invalid Route C input'):
            self.metric_step(op, [1, 1], [float('nan'), 0])
        with patch.object(op, 'transpose', side_effect=RuntimeError('physical failure')):
            with self.assertRaisesRegex(RuntimeError, 'physical failure'):
                self.metric_step(op, [1, 1], [-1, 3])
        _, _, _, args = self.metric_step(op, [1, 1], [-1, 3])
        with self.assertRaisesRegex(ValueError, 'native_direction is on meta'):
            method.update(*args[:3], torch.ones(2, device='meta'), *args[4:], controls(),
                          clean_response=torch.zeros(2))

    def test_finite_precision_cancellation_exercises_actual_gate(self):
        op = LinearOperator([[1., 0.], [0., 1.]])
        out, row, _, args = self.metric_step(op, [1, 1], [-.35, .45], clean=2**23)
        self.assertGreater(row['predicted_gain'], 0.)
        self.assertEqual(row['reason'], 'MEASURED_PROXY_NOT_DESCENT')
        self.assertEqual(row['candidate_H'], 1)
        self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))

    def test_real_256_dps_resizer_and_motion_with_db4(self):
        generator = torch.Generator().manual_seed(163)
        shape = (1, 3, 256, 256)
        wave = OrthogonalDWT2D(level=3)
        zaps = SimpleNamespace(device='cpu', dwt=wave)
        kernel = kernel_array()
        for dataset, task in driver.PRESETS[driver.PRESET]:
            with self.subTest(task=task):
                op = driver.runtime.make_operator(dict(dataset=dataset, task=task), 'cpu', kernel=kernel)
                q = torch.randn(shape, generator=generator) * .2
                clean = torch.randn(shape, generator=generator).clamp(-1, 1)
                scale = torch.tensor(.37).sqrt()
                base = op.H(clean)
                r = .25 * op.H(q / scale) + .2 * torch.randn(base.shape, generator=generator)
                args = (zaps, op, clean, q, r, scale.square(), .05)
                _, baseline, _ = original.diagonal_update(*args, controls())
                out, row, counts = method.update(*args, controls(), clean_response=base)
                self.assertEqual((row['eta'], row['scalar'], row['proxy_initial']),
                                 (baseline['eta'], baseline['scalar'], baseline['proxy_initial']))
                self.assertEqual(row['status'], 'ROUTE_C_ACCEPTED')
                self.assertGreater(row['original_sign']['reversals'], 0)
                self.assertEqual(row['output_sign']['reversals'], 0)
                self.assertEqual((row['projected_H'], counts['module_adjoint_actions']), (1, 1))
                measured = .5 * ((op.H(clean+out/scale)-base).double()-row['scalar']['weight']*r.double()).square().sum()
                self.assertEqual(float(measured), row['proxy_final'])

    def test_two_cell_production_with_archived_controls(self):
        a162_tests.SubbandTests.check_production(self, driver, 'sign-projection', 'route_c', candidate_adjoints=60,
                                                check_archived=self.check_archived)

    def check_archived(self, root, row, size, cell, kernel, network):
        case = row['case']
        folder = root/'cases'/case['key']
        prefix = torch.load(folder/'prefix.pt', weights_only=True, map_location='cpu')
        self.assertIsNotNone(prefix['optimizer']['state'])
        y = runner.checked_observation(case)['y']
        op = driver.runtime.make_operator(case, 'cpu', size=size, kernel=kernel)
        with patch.object(ImageNetDiffusionModel, '_load_model', return_value=network):
            model = ImageNetDiffusionModel('fixture', 'cpu')
        for arm in ('scalar', 'K1'):
            delta = driver.runtime.anchored_update(None) if arm == 'K1' else None
            out, detail = native.run_suffix(model, op, y, case, driver.ProjectedCase.native_arm(arm), prefix,
                                            config=cell['sampler'], diagonal=delta)
            stored = torch.load(folder/f'{arm}.pt', weights_only=True, map_location='cpu')
            self.assertTrue(torch.equal(out.view(torch.int32), stored.view(torch.int32)))
            self.assertEqual(detail['trace'], row['traces'][arm])
        candidate = torch.load(folder/'route_c.pt', weights_only=True, map_location='cpu')
        self.assertIsInstance(candidate, torch.Tensor)
        self.assertTrue(torch.isfinite(candidate).all())
        trace = row['traces']['route_c']
        self.assertTrue(any(point['status'] == 'ROUTE_C_ACCEPTED' for point in trace))
        self.assertEqual(driver.trace_summary(trace)['output']['reversals'], 0)
        self.assertEqual(trace[0]['eta'], row['traces']['K1'][0]['eta'])
        print('Route C archived CPU tensor/trace equality', case['task'],
              'accepted', row['arms']['route_c']['accepted_direction_steps'], flush=True)

    def test_hard_sample_failure_keeps_prefix_and_never_stores_null_output(self):
        case, config, op, model = harness('imagenet', 'motion_deblur')
        case['key'] = 'fixture'
        truth = torch.zeros((1, 3, 16, 16))
        y = op.H(truth) + .05
        adapter = driver.ProjectedCase(dict(sampler=config), case, None)
        adapter.arms = ('route_c', 'scalar', 'K1')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with patch.object(method, 'update', side_effect=ValueError('invalid Route C input')):
                with self.assertRaisesRegex(ValueError, 'invalid Route C input'):
                    p0.sample_case(case, path, truth, dict(y=y, mask=None), model,
                                   dict(effective_measurements=y.numel()), kernel=kernel_array(), experiment=adapter)
            self.assertFalse((path/'route_c.pt').exists())
            self.assertIsInstance(torch.load(path/'prefix.pt', weights_only=True)['optimizer'], dict)
            record = runner.rules.read(path/'run.json')
            self.assertEqual(record['phase'], 'route_c')
            self.assertEqual(record['counts']['route_c']['forwards'], 1)

    def test_frozen_screen_null_and_negative_controls(self):
        self.assertEqual(self.screen()['verdict'], 'candidate')
        self.assertEqual(self.screen(active=0)['verdict'], 'scalar_equivalent')
        self.assertEqual(self.screen(task='super_resolution', control=(-.48, -.045, .011))['verdict'], 'candidate')
        for k1_psnr in (0., .10):
            decision = self.screen(task='super_resolution', route=(-.10, 0., 0.), control=(k1_psnr, -.045, .011))
            self.assertEqual(decision['flags'], ['regression', 'K1_SR_degradation_unconfirmed'])
            self.assertEqual(decision['k1_unconfirmed_metrics'], ['psnr'])

    def test_review_regression_survives_clock_and_k1_control_failures(self):
        decision = self.screen(route=(-.10, 0., 0.), timing_ratio=1.11)
        self.assertEqual(decision['verdict'], 'overhead_exceeds_gate')
        self.assertEqual(decision['flags'], ['overhead_exceeds_gate', 'regression'])
        decision = self.screen(route=(-.10, 0., 0.), control=(.63, -.01, -.04), timing_ratio=1.)
        self.assertEqual(decision['verdict'], 'regression')
        self.assertEqual(decision['flags'], ['regression', 'K1_gain_unconfirmed'])
        self.assertEqual(decision['k1_unconfirmed_metrics'], ['ssim'])

    def test_motion_nonpositive_gain_in_each_metric_blocks_candidate(self):
        for index, metric in enumerate(driver.a162.QUALITY):
            for value in (0., .01 if metric == 'lpips' else -.01):
                with self.subTest(metric=metric, delta=value):
                    control = [.63, .03, -.04]
                    control[index] = value
                    decision = self.screen(control=control)
                    self.assertEqual(decision['verdict'], 'K1_gain_unconfirmed')
                    self.assertEqual(decision['flags'], ['K1_gain_unconfirmed'])
                    self.assertEqual(decision['k1_unconfirmed_metrics'], [metric])

    def test_three_flags_can_coexist_but_history_preempts_screening(self):
        values = dict(route=(-.10, 0., 0.), control=(0., -.01, .01), timing_ratio=1.11)
        decision = self.screen(**values)
        self.assertEqual(decision['flags'], ['overhead_exceeds_gate', 'regression', 'K1_gain_unconfirmed'])
        self.assertEqual(decision['k1_unconfirmed_metrics'], ['psnr', 'ssim', 'lpips'])
        decision = self.screen(**values, history_passed=False)
        self.assertEqual(decision['verdict'], 'historical_replay_differs')
        self.assertEqual(decision['flags'], ['historical_replay_differs'])
        self.assertIsNone(decision['k1_unconfirmed_metrics'])

    def test_frozen_clock_quality_and_motion_retention_cutoffs(self):
        self.assertEqual(self.screen(route=(.9*.64, .9*.03, -.9*.04), timing_ratio=1.10)['flags'], [])
        for metric, route in (('psnr', (.9*.64-.0001, .028, -.038)),
                              ('ssim', (.61, .9*.03-.0001, -.038)),
                              ('lpips', (.61, .028, -.9*.04+.0001))):
            with self.subTest(metric=metric):
                self.assertEqual(self.screen(route=route)['flags'], ['below_screen'])
        self.assertEqual(self.screen(control=(.7, .03, -.04))['flags'], ['below_screen'])
        sr = dict(task='super_resolution', control=(-.48, -.045, .011))
        self.assertEqual(self.screen(route=(.10, 0., 0.), **sr)['flags'], [])
        self.assertEqual(self.screen(route=(.10-.0001, 0., 0.), **sr)['flags'], ['below_screen'])
        self.assertEqual(self.screen(route=(-.05, -.002, .003), **sr)['flags'], ['below_screen'])

    @staticmethod
    def screen(task='motion_deblur', route=(.61, .028, -.038), control=(.63, .03, -.04), **overrides):
        def quality(values):
            return {name: dict(mean_delta=value, wins=10, worst={'delta': value})
                    for name, value in zip(driver.a162.QUALITY, values)}

        pairs = {'route_c_minus_scalar': quality(route), 'K1_minus_scalar': quality(control)}
        inputs = dict(history_passed=True, active=10, timing_ratio=1.02)
        return driver.screen(task, pairs, dict(psnr=.64, ssim=.03, lpips=-.04), **(inputs | overrides))

    def test_summary_reports_independent_flags_and_preempts_on_hard_gate(self):
        scalar = dict(psnr=25., ssim=.7, lpips=.2, raw_mse=.05, physical_rmse=.07)
        history_k1 = dict(scalar, psnr=25.64, ssim=.73, lpips=.16)
        sr_control = dict(scalar, psnr=24.52)
        sr_metrics = dict(scalar=scalar, K1=sr_control, route_c=dict(scalar, psnr=25.2))
        motion_metrics = dict(scalar=scalar, K1=dict(scalar, ssim=.69, lpips=.21),
                              route_c=dict(scalar, psnr=24.9))
        counts = dict.fromkeys(driver.a162.COUNTS, 0)
        rows = [dict(status='complete', group=f'imagenet_{task}', image=image, metrics=metrics,
                     traces={'route_c': [{'status': 'ROUTE_C_ACCEPTED', 'reason': 'qualified'}]},
                     counts=dict.fromkeys(driver.PHASES, counts),
                     historical_replay={'K1': {'passed': True}, 'scalar': {'passed': True}},
                     historical_quality=dict(scalar=scalar, K1=history),
                     seconds=dict(prefix=9., scalar=1., K1=1., route_c=tail))
                for task, metrics, history, tail in (('super_resolution', sr_metrics, sr_control, 1.),
                                                     ('motion_deblur', motion_metrics, history_k1, 2.1))
                for image in driver.IMAGES]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(driver.a162, 'write_csv'),
            patch.object(driver, 'trace_summary', return_value={}),
        ):
            root = Path(folder)
            status = dict(status='complete', wall_seconds=300.)
            driver.summarize(root, status, rows, {})
            report = runner.rules.read(root/'summary.json')
            self.assertEqual(report['quality_screen'], 'joint_screen_not_met')
            motion = report['groups']['motion_deblur']
            self.assertEqual(motion['screen']['flags'], ['overhead_exceeds_gate', 'regression', 'K1_gain_unconfirmed'])
            self.assertEqual(motion['screen']['verdict'], motion['verdict'])
            self.assertEqual(motion['screen']['k1_unconfirmed_metrics'], ['psnr', 'ssim', 'lpips'])
            summary = (root/'SUMMARY.txt').read_text()
            self.assertIn('Screen flags overhead_exceeds_gate, regression, K1_gain_unconfirmed', summary)
            self.assertIn('Unconfirmed K1 metrics psnr, ssim, lpips', summary)

            rows[-1]['historical_replay']['K1']['passed'] = False
            driver.summarize(root, status, rows, {})
            report = runner.rules.read(root/'summary.json')
            self.assertEqual(report['quality_screen'], 'joint_screen_not_met')
            motion = report['groups']['motion_deblur']
            self.assertEqual(motion['screen']['flags'], ['historical_replay_differs'])
            self.assertAlmostEqual(motion['paired']['route_c_minus_scalar']['psnr']['mean_delta'], -.10)

            with patch.object(driver, 'screen') as evaluate:
                driver.summarize(root, dict(status, status='incomplete', error='hard gate failed'), rows, {})
            evaluate.assert_not_called()
            report = runner.rules.read(root/'summary.json')
            self.assertEqual(report['quality_screen'], 'incomplete')
            for group in report['groups'].values():
                self.assertEqual(group['verdict'], 'incomplete')
                self.assertNotIn('screen', group)
