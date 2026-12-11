"""CPU geometry, numerical invariance, physical accounting and paired host regressions for A164 alpha_k1."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from modules.diffusion_model import ImageNetDiffusionModel
from modules.wavelet import OrthogonalDWT2D
from utils import a161_imagenet as p0
from utils import a164_alpha_diag as method
from utils import diag_a161_paper_table_completion as runner
from utils import diag_a164_alpha_diag as driver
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


class AlphaDiagTests(unittest.TestCase):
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

    def test_normalization_exact_equivalence_and_extreme_scales(self):
        generator = torch.Generator().manual_seed(164)
        for _ in range(20):
            matrix = torch.randn((3, 4), generator=generator)
            c = torch.randn((4,), generator=generator)
            r = torch.randn((3,), generator=generator)
            op = LinearOperator(matrix.tolist())
            out, row, _, _ = self.metric_step(op, c.tolist(), r.tolist())
            if row['status'] != 'ALPHA_K1_ACCEPTED':
                continue
            # Reference unnormalized FP64 formula: v_raw = c^2 * g, eta_raw = <g, v_raw> / ||A v_raw||^2
            p0_coeff = c.double() * row['scalar']['gamma']
            error = matrix.double() @ p0_coeff - row['scalar']['weight'] * r.double()
            g_ref = (matrix.T.double() @ error.float().double()) * (c != 0)
            v_raw = (c.double() ** 2) * g_ref
            num_raw = float((g_ref * v_raw).sum())
            resp_raw = matrix.double() @ v_raw
            den_raw = float((resp_raw * resp_raw).sum())
            eta_raw = num_raw / den_raw
            expected_raw = (p0_coeff - eta_raw * v_raw).float()
            torch.testing.assert_close(out, expected_raw, rtol=1e-5, atol=1e-6)
            self.assertGreater(row['descent_dot'], 0.)
            self.assertLess(row['proxy_final'], min(row['proxy_initial'], row['scalar_proxy']))

        # Extreme scales where unnormalized FP32 c^2 would underflow (1e-22)^2 = 1e-44 == 0
        # or overflow (1e20)^2 = 1e40 == inf.
        op = LinearOperator([[1., .2, 0.], [0., 1., -.3], [.1, 0., 1.]])
        for scale_factor in (1e-22, 1e-10, 1.0, 1e10):
            q_scaled = [scale_factor * 1.0, scale_factor * -2.0, scale_factor * 0.5]
            r_vec = [0.4, -0.3, 0.2]
            out, row, _, _ = self.metric_step(op, q_scaled, r_vec)
            # When scale_factor == 1e-22, c_scale clamps at 1e-12 so c_tilde = 1e-10, still safe in FP64;
            # at 1e-10 and 1e10, c_tilde is O(1) and alpha_k1 strictly descends without underflow/overflow.
            if scale_factor >= 1e-10:
                self.assertEqual(row['status'], 'ALPHA_K1_ACCEPTED', msg=f'scale={scale_factor} row={row}')
                self.assertGreater(row['proxy_drop'], 0.)
                self.assertLess(row['proxy_final'], min(row['proxy_initial'], row['scalar_proxy']))
            else:
                self.assertTrue(bool(torch.isfinite(out).all()))

    def test_quadratic_descent_optimality_and_backward_bridge(self):
        generator = torch.Generator().manual_seed(1640)
        accepted = 0
        for _ in range(30):
            matrix, q, r = (torch.randn(shape, generator=generator) for shape in ((3, 4), (4,), (3,)))
            op = LinearOperator(matrix.tolist())
            out, row, _, args = self.metric_step(op, q.tolist(), r.tolist())
            _, direct, _ = original.diagonal_update(*args, controls())
            self.assertEqual(row['scalar'], direct['scalar'])
            self.assertEqual(row['proxy_initial'], direct['proxy_initial'])
            if row['status'] != 'ALPHA_K1_ACCEPTED':
                continue
            accepted += 1
            self.assertGreaterEqual(row['descent_dot'], 0.)
            self.assertGreater(row['curvature'], method.CURVATURE_FLOOR)
            self.assertGreater(row['eta'], 0.)
            self.assertLess(row['proxy_final'], min(row['proxy_initial'], row['scalar_proxy']))
            self.assertGreater(row['proxy_drop'], 0.)
            # Verify exact 1D optimality along v = c_tilde^2 * g
            p0_coeff = q * row['scalar']['gamma']
            error = op.H(p0_coeff).double() - row['scalar']['weight'] * r.double()
            gradient = op.transpose(error.float()) * (q != 0)
            c_scale = max(float(q.detach().double().abs().max()), method.C_SCALE_FLOOR)
            c_tilde = q.detach().double() / c_scale
            v = ((c_tilde * c_tilde) * gradient.detach().double()).float()
            response = op.H(v).double()
            step = row['eta']
            grid = torch.linspace(0., 2. * step, 65, dtype=torch.float64)[:, None]
            costs = .5 * (error - grid * response).square().sum(dim=1)
            opt_cost = float(.5 * (error - step * response).square().sum())
            self.assertLessEqual(opt_cost, float(costs.min()) + 1e-12)
            out.sum().backward()
            self.assertTrue(torch.equal(args[3].grad, torch.full((4,), row['scalar']['gamma'])))
        self.assertGreater(accepted, 10)

    def test_zero_scalar_zero_support_degenerate_curvature_and_fallbacks(self):
        op = LinearOperator(torch.eye(3).tolist())
        # Zero scalar (gamma == 0) with nonzero support can still move and descend
        out, row, _, args = self.metric_step(op, [1, -1, 0], [-3, -2, 100])
        self.assertEqual(row['scalar']['gamma'], 0.)
        self.assertEqual(row['status'], 'ALPHA_K1_ACCEPTED')
        self.assertIsNone(row['relative_displacement'])
        self.assertGreater(row['displacement_norm'], 0.)
        self.assertGreater(row['proxy_drop'], 0.)
        self.assertEqual(float(out[2]), 0.)
        out.sum().backward()
        self.assertTrue(torch.equal(args[3].grad, torch.zeros(3)))

        # Zero support -> ZERO_PROXY_GRADIENT fallback
        out, row, _, args = self.metric_step(op, [0, 0, 0], [1, 2, 3])
        self.assertEqual((row['status'], row['reason']), ('SCALAR_FALLBACK', 'ZERO_PROXY_GRADIENT'))
        self.assertEqual((row['curvature_H'], row['proxy_drop'], row['displacement_norm']), (0, 0., 0.))
        self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))
        out.sum().backward()
        self.assertTrue(torch.equal(args[3].grad, torch.zeros(3)))

        # Degenerate curvature (<= 1e-24), nonfinite curvature, nonfinite candidate proxy
        # Calls to op.H: 1=clean, 2=q, 3=p0, 4=scalar, 5=curvature(v), 6=candidate
        for call, response, reason in ((5, [1e-13, 0.], 'DEGENERATE_CURVATURE'),
                                       (5, [0., 0.], 'DEGENERATE_CURVATURE'),
                                       (5, [0., float('nan')], 'NONFINITE_CURVATURE'),
                                       (6, [0., float('nan')], 'NONFINITE_CANDIDATE_PROXY')):
            op2 = LinearOperator([[1., 0.], [0., 1.]])
            h = op2.H
            calls = []

            def substitute(image):
                calls.append(image)
                return torch.tensor(response) if len(calls) == call else h(image)

            with patch.object(op2, 'H', side_effect=substitute):
                out, row, _, args = self.metric_step(op2, [1, 1], [-1, 3])
            self.assertEqual((row['status'], row['reason']), ('SCALAR_FALLBACK', reason))
            self.assertEqual((row['proxy_drop'], row['displacement_norm']), (0., 0.))
            self.assertEqual(row['proxy_final'], row['scalar_proxy'])
            self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))
            out.sum().backward()
            self.assertTrue(torch.equal(args[3].grad, torch.full((2,), row['scalar']['gamma'])))

        # Hard failures raise
        op2 = LinearOperator([[1., 0.], [0., 1.]])
        with self.assertRaisesRegex(ValueError, 'Invalid alpha_k1 input'):
            self.metric_step(op2, [1, 1], [float('nan'), 0])
        with patch.object(op2, 'transpose', side_effect=RuntimeError('physical failure')):
            with self.assertRaisesRegex(RuntimeError, 'physical failure'):
                self.metric_step(op2, [1, 1], [-1, 3])
        _, _, _, args = self.metric_step(op2, [1, 1], [-1, 3])
        with self.assertRaisesRegex(ValueError, 'native_direction is on meta'):
            method.update(*args[:3], torch.ones(2, device='meta'), *args[4:], controls(),
                          clean_response=torch.zeros(2))

    def test_finite_precision_cancellation_exercises_actual_gate(self):
        op = LinearOperator([[1., 0.], [0., 1.]])
        out, row, _, args = self.metric_step(op, [1, 1], [-.15, .25], clean=2**23)
        self.assertGreater(row['predicted_gain'], 0.)
        self.assertEqual((row['status'], row['reason']), ('SCALAR_FALLBACK', 'MEASURED_PROXY_NOT_DESCENT'))
        self.assertEqual(row['candidate_H'], 1)
        self.assertEqual(row['proxy_drop'], 0.)
        self.assertTrue(torch.equal(out, row['scalar']['gamma'] * args[3]))

    def test_real_256_dps_resizer_and_motion_with_db4(self):
        generator = torch.Generator().manual_seed(164)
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
                self.assertEqual((row['scalar'], row['proxy_initial']),
                                 (baseline['scalar'], baseline['proxy_initial']))
                self.assertEqual(row['status'], 'ALPHA_K1_ACCEPTED')
                self.assertGreater(row['descent_dot'], 0.)
                self.assertGreater(row['curvature'], method.CURVATURE_FLOOR)
                self.assertGreater(row['proxy_drop'], 0.)
                self.assertGreater(row['relative_displacement'], 0.)
                self.assertEqual((row['curvature_H'], row['candidate_H'], counts['module_adjoint_actions']), (1, 1, 1))
                measured = .5 * ((op.H(clean+out/scale.square().sqrt())-base).double()
                                 - row['scalar']['weight']*r.double()).square().sum()
                self.assertAlmostEqual(float(measured), row['proxy_final'], delta=1e-12)

    def test_two_cell_production_with_archived_controls(self):
        a162_tests.SubbandTests.check_production(self, driver, 'alpha-diag', 'alpha_k1', candidate_adjoints=60,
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
            out, detail = native.run_suffix(model, op, y, case, driver.AlphaDiagCase.native_arm(arm), prefix,
                                            config=cell['sampler'], diagonal=delta)
            stored = torch.load(folder/f'{arm}.pt', weights_only=True, map_location='cpu')
            self.assertTrue(torch.equal(out.view(torch.int32), stored.view(torch.int32)))
            self.assertEqual(detail['trace'], row['traces'][arm])
        candidate = torch.load(folder/'alpha_k1.pt', weights_only=True, map_location='cpu')
        self.assertIsInstance(candidate, torch.Tensor)
        self.assertTrue(torch.isfinite(candidate).all())
        trace = row['traces']['alpha_k1']
        self.assertTrue(any(point['status'] == 'ALPHA_K1_ACCEPTED' for point in trace))
        summary = driver.trace_summary(trace)
        self.assertEqual(summary['accepted_steps'] + summary['fallback_steps'], len(trace))
        self.assertIsNotNone(summary['descriptives']['proxy_drop']['min_median_max'])
        self.assertIsNotNone(summary['descriptives']['relative_displacement']['min_median_max'])
        self.assertLessEqual(row['counts']['alpha_k1']['base_H_actions'], 181)
        print('alpha_k1 archived CPU tensor/trace equality', case['task'],
              'accepted', summary['accepted_steps'], 'fallbacks', summary['fallback_steps'], flush=True)

    def test_hard_sample_failure_keeps_prefix_and_never_stores_null_output(self):
        case, config, op, model = harness('imagenet', 'motion_deblur')
        case['key'] = 'fixture'
        truth = torch.zeros((1, 3, 16, 16))
        y = op.H(truth) + .05
        adapter = driver.AlphaDiagCase(dict(sampler=config), case, None)
        adapter.arms = ('alpha_k1', 'scalar', 'K1')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            with patch.object(method, 'update', side_effect=ValueError('invalid alpha_k1 input')):
                with self.assertRaisesRegex(ValueError, 'invalid alpha_k1 input'):
                    p0.sample_case(case, path, truth, dict(y=y, mask=None), model,
                                   dict(effective_measurements=y.numel()), kernel=kernel_array(), experiment=adapter)
            self.assertFalse((path/'alpha_k1.pt').exists())
            self.assertIsInstance(torch.load(path/'prefix.pt', weights_only=True)['optimizer'], dict)
            record = runner.rules.read(path/'run.json')
            self.assertEqual(record['phase'], 'alpha_k1')
            self.assertEqual(record['counts']['alpha_k1']['forwards'], 1)

    def test_screen_and_summary_reporting(self):
        def quality(values):
            return {name: dict(mean_delta=value, wins=10, worst={'delta': value})
                    for name, value in zip(driver.a162.QUALITY, values)}

        def eval_screen(task='motion_deblur', cand=(.61, .028, -.038), control=(.63, .03, -.04), **overrides):
            pairs = {'alpha_k1_minus_scalar': quality(cand), 'K1_minus_scalar': quality(control)}
            inputs = dict(history_passed=True, active=10, timing_ratio=1.02)
            return driver.screen(task, pairs, dict(psnr=.64, ssim=.03, lpips=-.04), **(inputs | overrides))

        self.assertEqual(eval_screen()['verdict'], 'candidate')
        self.assertEqual(eval_screen(active=0)['verdict'], 'scalar_equivalent')
        self.assertEqual(eval_screen(task='super_resolution', cand=(.12, .001, -.001),
                                     control=(-.48, -.045, .011))['verdict'], 'candidate')
        self.assertEqual(eval_screen(cand=(-.10, 0., 0.), timing_ratio=1.11)['flags'],
                         ['overhead_exceeds_gate', 'regression'])
        self.assertEqual(eval_screen(history_passed=False)['flags'], ['historical_replay_differs'])

        scalar = dict(psnr=25., ssim=.7, lpips=.2, raw_mse=.05, physical_rmse=.07)
        history_k1 = dict(scalar, psnr=25.64, ssim=.73, lpips=.16)
        sr_control = dict(scalar, psnr=24.52)
        sr_metrics = dict(scalar=scalar, K1=sr_control, alpha_k1=dict(scalar, psnr=25.2))
        motion_metrics = dict(scalar=scalar, K1=history_k1, alpha_k1=dict(scalar, psnr=25.60, ssim=.728, lpips=.162))
        counts = dict.fromkeys(driver.a162.COUNTS, 0)
        sample_trace = [
            dict(status='ALPHA_K1_ACCEPTED', reason='MEASURED_DESCENT', eta=1.5, descent_dot=.2, curvature=.13,
                 proxy_drop=.01, relative_proxy_drop=.05, relative_displacement=.02, displacement_norm=.1,
                 predicted_gain=.015, curvature_H=1, candidate_H=1, scalar_check_H=1),
            dict(status='SCALAR_FALLBACK', reason='DEGENERATE_CURVATURE', eta=None, descent_dot=0., curvature=0.,
                 proxy_drop=0., relative_proxy_drop=0., relative_displacement=0., displacement_norm=0.,
                 predicted_gain=None, curvature_H=1, candidate_H=0, scalar_check_H=1),
        ]
        rows = [dict(status='complete', group=f'imagenet_{task}', image=image, metrics=metrics,
                     traces={'alpha_k1': sample_trace},
                     counts=dict.fromkeys(driver.PHASES, counts),
                     historical_replay={'K1': {'passed': True}, 'scalar': {'passed': True}},
                     historical_quality=dict(scalar=scalar, K1=history),
                     seconds=dict(prefix=9., scalar=1., K1=1., alpha_k1=1.02))
                for task, metrics, history in (('super_resolution', sr_metrics, sr_control),
                                               ('motion_deblur', motion_metrics, history_k1))
                for image in driver.IMAGES]
        with tempfile.TemporaryDirectory() as folder, patch.object(driver.a162, 'write_csv'):
            root = Path(folder)
            driver.summarize(root, dict(status='complete', wall_seconds=300.), rows, {})
            report = runner.rules.read(root/'summary.json')
            self.assertEqual(report['quality_screen'], 'candidate')
            audit = report['groups']['super_resolution']['coefficient_audit']
            self.assertEqual((audit['accepted_steps'], audit['fallback_steps']), (10, 10))
            self.assertEqual(audit['fallback_reasons'], {'DEGENERATE_CURVATURE': 10})
            self.assertIsNotNone(audit['descriptives']['proxy_drop']['mean'])
            self.assertIsNotNone(audit['descriptives']['relative_displacement']['mean'])
