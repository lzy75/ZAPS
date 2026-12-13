"""CPU coverage of eight-arm dispatch, native prefix pairing, operators and verdicts."""
from pathlib import Path
import copy
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.zaps_algorithm import build_irregular_timesteps
from utils import diag_a161_paper_table_completion as runner
from utils import diag_k1_step_controls as driver
from utils import k1_step_controls as method
from utils.test_a161_scalar_anchor import harness
from utils.test_a164_alpha_diag import LinearOperator, controls


class K1ControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def step(self, arm, matrix, q, residual, sigma=.05):
        op = LinearOperator(matrix)
        q = torch.tensor(q, dtype=torch.float32, requires_grad=True)
        clean = torch.zeros_like(q)
        wave = SimpleNamespace(analysis=lambda x: x, synthesis=lambda x: x)
        args = (SimpleNamespace(device='cpu', dwt=wave), op, clean, q,
                torch.tensor(residual), torch.tensor(1.), sigma)
        out, point, counts = method.update(arm, *args, controls(), clean_response=op.H(clean))
        out.sum().backward()
        torch.testing.assert_close(q.grad, torch.ones_like(q), rtol=0, atol=0)
        return out.detach(), point, counts, args

    def test_bounded_and_ridge_formula_with_rank_deficient_operator(self):
        matrix, q, r = [[1., 0., 0.], [0., .01, 0.]], [1., 1e-5, 2.], [1., 1.]
        for arm in (*method.RADII, *method.DAMPING):
            with self.subTest(arm=arm):
                out, row, _, _ = self.step(arm, matrix, q, r, sigma=.001)
                self.assertEqual(row['status'], 'STEP_ACCEPTED')
                self.assertLess(row['proxy_final'], row['proxy_initial'])
                self.assertAlmostEqual(float(out[-1]), row['scalar']['gamma'] * q[-1], delta=2e-7)
                if arm in method.RADII:
                    self.assertTrue(row['radius_hit'])
                    self.assertAlmostEqual(row['relative_displacement'], method.RADII[arm], places=6)
                else:
                    expected = 1. / (row['c_g'] + method.DAMPING[arm] * max(row['c_g'], row['c_q']))
                    self.assertAlmostEqual(row['eta'] / expected, 1.)
        _, inactive, _, _ = self.step('radius_050', [[1., 0.], [0., 1.]], [1., 1.], [1.01, .99])
        self.assertFalse(inactive['radius_hit'])
        self.assertEqual(inactive['eta_ratio'], 1.)

    def test_gate_reasons_and_native_pass_through(self):
        for matrix, q, r, sigma, reason in (
            ([[1., 0.], [0., 1.]], [1., 1.], [.0001, 0.], .05, 'NOISE_FLOOR'),
            ([[1., 0.], [0., 1.]], [1., 1.], [1., 1.], .05, 'NOISE_FLOOR'),
            ([[1., 0.], [0., .01]], [1., 1e-5], [1., 1.], .001, 'WEAK_RESPONSE'),
            ([[1., 0.], [0., .01]], [1., 1e-5], [1., .00135], .001, 'NOISE_FLOOR_AND_WEAK_RESPONSE'),
        ):
            with self.subTest(reason=reason, r=r):
                out, point, _, args = self.step('gate', matrix, q, r, sigma)
                self.assertEqual(point['reason'], reason)
                self.assertTrue(torch.equal(out, point['scalar']['gamma'] * args[3].detach()))
        out, point, _, args = self.step('gate', [[1., 0.], [0., 1.]], [1., 1.], [1., 3.])
        baseline, _, _ = driver.runtime.anchored_update(None)(*args, controls())
        self.assertEqual(point['status'], 'STEP_ACCEPTED')
        self.assertTrue(torch.equal(out, baseline.detach()))

    def test_zero_anchor_policies_and_no_grad_contract(self):
        matrix, q, r = [[1., 0.], [0., 1.]], [1., 1.], [1., -2.]
        out, row, _, _ = self.step('radius_015', matrix, q, r)
        self.assertEqual(row['reason'], 'ZERO_IMAGE_ANCHOR')
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        _, ridge, _, args = self.step('ridge_100', matrix, q, r)
        self.assertEqual(ridge['status'], 'STEP_ACCEPTED')
        with torch.no_grad():
            fallback, _, _ = method.update('radius_015', *args, controls(), clean_response=args[1].H(args[2]))
            self.assertFalse(fallback.requires_grad)
        _, zero, _, _ = self.step('ridge_100', matrix, q, [0., 0.])
        self.assertEqual(zero['reason'], 'ZERO_PROXY_GRADIENT')

    def test_shared_prefix_eight_arm_on_both_physical_operators(self):
        for _, task in driver.PRESETS[driver.PRESET]:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                case, cfg, _, model = harness('imagenet', task)
                cfg.update(num_steps=30, schedule=[15, 10, 5])
                case.update(key='fixture', grid=build_irregular_timesteps(1000, cfg['schedule']).tolist()[::-1])
                kernel = np.zeros((61, 61), np.float32)
                kernel[30, 29:32] = [.2, .6, .2]
                op = driver.runtime.make_operator(case, 'cpu', kernel=kernel, size=16)
                truth = torch.rand((1, 3, 16, 16), generator=torch.Generator().manual_seed(7)) - .5
                y = op.H(truth)
                y += .05 * torch.randn(y.shape, generator=torch.Generator().manual_seed(8))
                adapter = driver.StepCase(dict(sampler=cfg), case, None)
                with patch.object(driver.p0, 'metrics', return_value=dict(psnr=1., ssim=.5, lpips=.3, raw_mse=.2)):
                    row = driver.p0.sample_case(case, Path(directory), truth, dict(y=y, mask=None), model,
                                                dict(effective_measurements=y.numel()),
                                                kernel=kernel, experiment=adapter)
                self.assertEqual(set(row['arms']), set(driver.ARMS))
                self.assertEqual(sum(x['forwards'] for x in row['counts'].values()), 510)
                self.assertEqual(sum(x['optimizer_backward_completed'] for x in row['counts'].values()), 17)
                self.assertTrue(all(x['matched'] for x in row['pairing']['suffix_rng_by_arm'].values()))
                self.assertEqual(len(list(Path(directory).glob('prefix.pt'))), 1)
                self.assertTrue(all(row['counts'][arm]['base_H_actions'] <= 181 for arm in method.CANDIDATES))
                invalid = copy.deepcopy(row['counts']['ridge_100'])
                invalid['base_H_actions'] += 1
                with self.assertRaisesRegex(ValueError, 'Physical ledger differs'):
                    driver.verify_candidate('ridge_100', adapter.traces['ridge_100'], invalid, adapter.grid, task)
                with patch.object(driver, 'PRESETS', {driver.PRESET: (('imagenet', task),)}), \
                     patch.object(driver, 'IMAGES', ('00000',)), patch.object(driver, 'TOTAL_F', 510), \
                     patch.object(driver, 'TOTAL_B', 17):
                    driver.verify_budget([row], runner.attempt_cost([row]))

    def test_post_scoring_and_historical_failure_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'cases' / 'fixture'
            folder.mkdir(parents=True)
            rng = dict(sha256='fixture-rng')
            matches = dict(initial='fixture-rng', entry_cpu_rng='fixture-rng', entry_cuda_rng='',
                           final_cpu_rng='fixture-rng', final_cuda_rng='')
            quality = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.04)
            case = dict(key='fixture', image_id='00001', task='motion_deblur',
                        a164_y_sha256='frozen-y', a164_rng=matches,
                        historical_quality={'scalar': quality, 'K1': quality})
            cell = dict(reference={'archive_commit': 'fixture-inputs'}, cases=[dict(image_id='00000')],
                        kernel=None)
            point = dict(c_g=1., c_q=1., relative_displacement=.2, eta=1., t=5,
                         scalar=dict(predicted_residual=.4, noise_energy=.05))
            outputs = {arm: torch.full((1, 3, 4, 4), .25) for arm in driver.ARMS}
            row = dict(case=case, observation=dict(y=dict(sha256='frozen-y')), device_environment={},
                       pairing=dict(initial_noise=rng, entry_cpu_rng=rng, final_cpu_rng=rng,
                                    entry_cuda_rng=[], final_cuda_rng=[]),
                       arms={arm: dict(metrics=dict(quality, physical_rmse=.2)) for arm in driver.ARMS})
            row['arms']['K1']['metrics']['psnr'] = 10.
            adapter = SimpleNamespace(outputs=outputs, traces={'K1': [point]})
            payload = dict(mean=torch.zeros_like(outputs['scalar']), mask=None)
            with patch.object(runner, 'checked_observation', return_value=payload), \
                 patch.object(driver.runtime, 'make_operator', return_value=SimpleNamespace(H=lambda tensor: tensor)):
                with self.assertRaisesRegex(ValueError, 'A164 control/RNG replay failed'):
                    driver.finish_case(root, cell, row, adapter)
            saved = json.loads((folder / 'run.json').read_text())
            self.assertFalse(saved['historical_replay']['K1']['passed'])
            self.assertEqual(saved['arms']['K1']['metrics']['clean_physical_rmse'], .25)
            self.assertEqual(saved['phase'], 'historical_replay')
            self.assertEqual(saved['offline_scoring']['H'], 8)
            self.assertEqual(len(saved['same_state_replay']), 1)

    def test_cached_same_state_controls_and_incompatible_motion_reference(self):
        point = dict(c_g=1., c_q=2., relative_displacement=.3, eta=1., t=5,
                     scalar=dict(predicted_residual=.4, noise_energy=.05))
        row = driver.replay_steps(point)
        self.assertAlmostEqual(row['eta_ratio']['radius_015'], .5)
        self.assertAlmostEqual(row['predicted_relative_proxy_gain']['radius_015'], .75)
        self.assertAlmostEqual(row['eta_ratio']['ridge_010'], 1. / 1.2)
        self.assertEqual(row['eta_ratio']['gate'], 1.)
        base = {metric: dict(mean_delta=value, wins=0) for metric, value in
                zip(('psnr', 'ssim', 'lpips'), (-.1, -.01, .01))}
        self.assertIsNone(driver.passes('motion_deblur', {'gate_minus_scalar': base,
                          'K1_minus_scalar': {'psnr': {'mean_delta': 0.}}}, 'gate'))

    def test_report_artifacts_can_serialize_partial_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            driver.summarize(root, dict(status='incomplete', error='fixture'), [], {})
            self.assertIn('fixture', (root / 'SUMMARY.txt').read_text())
            self.assertTrue((root / 'paired_per_image.csv').is_file())
            self.assertTrue((root / 'clean_physical_rmse.csv').is_file())

    def test_control_source_coverage_and_joint_thresholds(self):
        self.assertEqual(len(driver.read_reference('a164_controls.csv')), 20)
        self.assertEqual(len(driver.read_reference('a161d_combination.csv')), 10)
        self.assertEqual(len(driver.ARMS), 8)
        current = {m: dict(mean_delta=value, wins=8) for m, value in
                   zip(('psnr', 'ssim', 'lpips'), (.10, .01, -.01))}
        pairs = {'gate_minus_scalar': current, 'K1_minus_scalar': {'psnr': {'mean_delta': .64}}}
        self.assertTrue(driver.passes('super_resolution', pairs, 'gate'))
        self.assertFalse(driver.passes('motion_deblur', pairs, 'gate'))
        current['psnr']['mean_delta'] = .58
        self.assertTrue(driver.passes('motion_deblur', pairs, 'gate'))


if __name__ == '__main__':
    unittest.main()
