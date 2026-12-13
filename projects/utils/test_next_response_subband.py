"""CPU math, true denoising state, exact accounting and native branch regression."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils import diag_a161_paper_table_completion as runner
from utils import diag_next_response_subband as driver
from utils import next_response_subband as method
from utils import paper_clock_alignment as protocol
from utils.test_a161_scalar_anchor import harness


class NextResponseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matched_real_probes_and_distinct_gains(self):
        posterior = torch.zeros(4)
        anchor = torch.ones(4)
        parts = tuple(torch.eye(4))
        y = torch.tensor([1.8, .2, 1.5, .5])
        trajectories = {}
        for arm in method.TRUE_ARMS:
            calls = []

            def forward(z):
                calls.append(z.clone())
                return z

            result, report = method.evaluate(arm, anchor, anchor, parts, y, .05, forward, posterior=posterior)
            self.assertEqual(len(calls), method.EVALS)
            self.assertEqual(len(report['measured_candidates']), 2)
            trajectories[arm] = (calls, result, report)
        scalar, diagonal = (trajectories[arm] for arm in method.TRUE_ARMS)
        for left, right in zip(scalar[0][:9], diagonal[0][:9]):
            self.assertTrue(torch.equal(left, right))
        self.assertTrue(torch.equal(scalar[1], anchor))
        self.assertEqual(diagonal[2]['applied_fraction'], 1.)
        self.assertLess(diagonal[2]['target_loss_final'], scalar[2]['target_loss_final'])
        self.assertGreaterEqual(float(diagonal[1].min()), 0.)
        self.assertLessEqual(float(diagonal[1].max()), 2.)

    def test_real_checks_reject_modelled_improvement_and_zero_still_counts(self):
        anchor = torch.ones(4)
        parts = tuple(torch.eye(4))
        y = torch.tensor([1.8, .2, 1.5, .5])
        states = []

        def nonlinear(z):
            states.append(z.clone())
            return z if len(states) <= 9 else -z

        result, row = method.evaluate('real_subband', anchor, anchor, parts, y, .05, nonlinear,
                                      posterior=torch.zeros_like(anchor))
        self.assertTrue(torch.equal(result, anchor))
        self.assertEqual(row['applied_fraction'], 0.)
        self.assertLess(row['projected_subband_loss'], row['projected_scalar_loss'])
        zeros = torch.zeros(4)
        result, row = method.evaluate('real_subband', anchor, zeros, [zeros] * 4, y, .05, lambda z: z,
                                      posterior=anchor)
        self.assertTrue(torch.equal(result, zeros))
        self.assertEqual(row['lookahead_F'], 11)

    def test_rank_deficient_box_and_uniform_feasibility(self):
        for matrix in (np.zeros((4, 4)), np.ones((4, 4)), np.diag([1., 0., .2, .4])):
            target = np.ones(4)
            scalar, band, _ = method.fit_compact(matrix, target)
            self.assertTrue(np.all(scalar == scalar[0]))
            self.assertLessEqual(np.max(np.abs(band)), 1.)
            self.assertLessEqual(np.linalg.norm(matrix @ band - target),
                                 np.linalg.norm(matrix @ scalar - target))

    def test_numerical_fit_fallback_keeps_full_budget(self):
        anchor = torch.ones(4)
        calls = []

        def forward(state):
            calls.append(state)
            return state

        with patch('scipy.optimize.lsq_linear', side_effect=np.linalg.LinAlgError('singular fixture')):
            result, row = method.evaluate('real_subband', anchor, anchor, tuple(torch.eye(4)),
                                          torch.tensor([1.8, .1, 1.4, .5]), .05, forward,
                                          posterior=torch.zeros(4))
        self.assertEqual(row['fit_status'], 'NUMERICAL_FALLBACK')
        self.assertEqual(len(calls), 11)
        self.assertTrue(torch.equal(result, anchor))

    def test_frozen_csv_and_driver_dispatch(self):
        self.assertEqual(len(driver.paired.file_id(driver.REFERENCE, driver.REFERENCE_SHA)['sha256']), 64)
        self.assertEqual((driver.TOTAL_F, driver.TOTAL_B), (8520, 240))
        with patch('sys.argv', ['example', 'next-response', 'preflight', '--root', '/tmp/test-next-response']):
            self.assertEqual(runner.parser().parse_args().stage, 'next-response')

    def test_three_matched_suffixes_on_real_operators_and_paper_scalar(self):
        for _, task in driver.PRESETS[driver.PRESET]:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temp:
                case, cfg, _, model = harness('imagenet', task)
                cfg.update(num_steps=30, schedule=[15, 10, 5], img_size=32, level=3)
                case.update(key='fixture', grid=protocol.grid()[::-1])
                kernel = np.zeros((61, 61), np.float32)
                kernel[30, 29:32] = [.2, .6, .2]
                op = driver.runtime.make_operator(case, 'cpu', kernel=kernel, size=32)
                truth = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(7)) - .5
                y0 = op.H(truth)
                y = y0 + .05 * torch.randn(y0.shape, generator=torch.Generator().manual_seed(8))
                adapter = driver.NextResponseCase(dict(sampler=cfg), case, None)
                folder = Path(temp)
                with patch.object(driver.p0, 'metrics', return_value=dict(psnr=1., ssim=.5, lpips=.3, raw_mse=.2)):
                    row = driver.p0.sample_case(case, folder, truth, dict(y=y, mask=None), model,
                                                dict(effective_measurements=y.numel()),
                                                kernel=kernel, experiment=adapter)
                self.assertEqual(sum(count['forwards'] for count in row['counts'].values()), 426)
                self.assertEqual(row['arms']['scalar']['method_equivalent_forwards'], 300)
                self.assertTrue(all(row['arms'][arm]['method_equivalent_forwards'] == 333 for arm in method.TRUE_ARMS))
                self.assertTrue(all(rec['matched'] for rec in row['pairing']['suffix_rng_by_arm'].values()))
                self.assertEqual(len(list(folder.glob('prefix.pt'))), 1)
                self.assertEqual([row['counts'][arm]['calls'] for arm in method.TRUE_ARMS],
                                 [adapter.next_policy('real_scalar')[1]] * 2)
                self.assertEqual([pt['next_response']['response_t'] for pt in adapter.traces['real_subband']
                                  if 'next_response' in pt], [666, 333, 95])
                parent_prefix = torch.load(folder / 'prefix.pt', weights_only=True)
                original, detail = driver.runtime.native.run_suffix(
                    model, op, y, case, adapter.native_arm('scalar'), parent_prefix, config=cfg)
                self.assertTrue(torch.equal(original, adapter.outputs['scalar']))
                self.assertEqual(detail['trace'], adapter.traces['scalar'])
                invalid = copy.deepcopy(row['counts']['real_subband'])
                invalid['base_H_actions'] += 1
                with self.assertRaisesRegex(ValueError, 'Physical ledger differs'):
                    adapter.verify_suffix('real_subband', adapter.traces['real_subband'], invalid,
                                          dict(effective_measurements=y.numel()))
                with patch.object(driver, 'PRESETS', {driver.PRESET: (('imagenet', task),)}), \
                     patch.object(driver, 'IMAGES', ('00000',)), patch.object(driver, 'TOTAL_F', 426), \
                     patch.object(driver, 'TOTAL_B', 12):
                    driver.verify_budget([row], runner.attempt_cost([row]))

    def test_incomplete_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            driver.summarize(root, dict(status='incomplete', error='fixture error'), [], {})
            self.assertIn('fixture error', (root / 'SUMMARY.txt').read_text())
            self.assertTrue((root / 'paired_per_image.csv').is_file())


if __name__ == '__main__':
    unittest.main()
