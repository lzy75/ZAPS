"""CPU numerical, protocol and failure regressions for the A161 depth diagnostic."""
import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from utils import a161_imagenet as p0
from utils import a161_sr_depth as depth
from utils import a161_sr_evidence as ev
from utils import diag_a161_imagenet_sr_depth as runner
from utils.test_a161_imagenet import SyntheticScore

rule = p0.protocol


def module_counts():
    return dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0)


def geometry(weights=None, target=None):
    weights = torch.tensor(weights or [.2, .45, 1., 1.6]).view(1, 1, 2, 2)
    op = SimpleNamespace(H=lambda x:weights*x, transpose=lambda x:weights*x)
    wave = SimpleNamespace(analysis=lambda x:x, synthesis=lambda x:x)
    q = torch.tensor([1., 1., 1., 0.]).view_as(weights).requires_grad_()
    residual = torch.tensor(target or [1., .7, 2., 1.]).view_as(q)
    return SimpleNamespace(dwt=wave), op, torch.zeros_like(q), q, residual, torch.tensor(1.), .05


def execute(inputs, k):
    trace = []
    count = dict.fromkeys(depth.PHYSICAL, 0)
    original = p0.runtime.repaired.exact_diagonal_with_native_straight_through
    output, detail, _ = depth.direction_hook(original, k, trace, count, lambda *a: None)(*inputs, module_counts())
    return output, detail, trace[0]


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_parent_step_exact_and_bridge_after_continuation(self):
        inputs = geometry()
        q = inputs[3]
        original, expected, _ = p0.runtime.repaired.exact_diagonal_with_native_straight_through(
            *inputs, module_counts())
        upstream = torch.tensor([.5, -2., 3., 7.]).view_as(q)
        one, info, row = execute(inputs, 1)
        four, info4, row4 = execute(inputs, 4)
        self.assertTrue(torch.equal(one, original))
        self.assertEqual(info, expected)
        self.assertEqual(info4, expected)
        self.assertEqual(row['accepted'], 1)
        self.assertEqual(row4['accepted'], 4)
        self.assertLess(row4['proxy_final'], row['proxy_final'])
        self.assertFalse(torch.equal(one, four))
        self.assertEqual(four.flatten()[-1].item(), 0.)
        for result in (one, four):
            (gradient,) = torch.autograd.grad(result, q, upstream)
            torch.testing.assert_close(gradient, upstream, rtol=0., atol=0.)

    def test_parent_fallback_zero_gradient_unchanged(self):
        inputs = geometry(target=[0., 0., 0., 0.])
        one, _, _ = execute(inputs, 1)
        four, _, row = execute(inputs, 4)
        self.assertTrue(torch.equal(one, four))
        self.assertEqual(row['parent_status'], 'ZERO_PROXY_GRADIENT')
        self.assertEqual(row['stop'], 'parent_fallback')
        torch.testing.assert_close(torch.autograd.grad(four.sum(), inputs[3])[0],
                                   torch.ones_like(four), rtol=0., atol=0.)

    def test_parent_fallback_zero_curvature_unchanged(self):
        inputs = geometry(weights=[0., 0., 0., 0.])
        inputs[1].transpose = lambda residual: torch.ones_like(residual)
        one, _, _ = execute(inputs, 1)
        four, _, row = execute(inputs, 4)
        self.assertTrue(torch.equal(one, four))
        self.assertEqual(row['parent_status'], 'ZERO_PROXY_CURVATURE')
        self.assertEqual(row['stop'], 'parent_fallback')
        self.assertFalse(row['continuation'])

    def test_gradient_threshold_returns_original_bridge(self):
        inputs = geometry(weights=[1., 1., 1., 1.])
        one, _, _ = execute(inputs, 1)
        four, _, row = execute(inputs, 4)
        self.assertTrue(torch.equal(one, four))
        self.assertEqual(row['accepted'], 1)
        self.assertEqual(row['stop'], 'projected_gradient_tolerance')
        self.assertLessEqual(row['continuation'][0]['relative_projected_gradient'], depth.GRAD_RTOL)
        torch.testing.assert_close(torch.autograd.grad(four.sum(), inputs[3])[0],
                                   torch.ones_like(four), rtol=0., atol=0.)

    def test_degenerate_scalar_start_and_recomputed_proxy_hard_gate(self):
        z, op, clean, q, residual, alpha, sigma = geometry()
        orig = p0.runtime.repaired.exact_diagonal_with_native_straight_through
        first, detail, _, tensors = depth.parent_step(orig, z, op, clean, q, residual, alpha, sigma,
                                                      module_counts())
        op.transpose = torch.zeros_like
        row = dict(accepted=1, continuation=[])
        delta = depth.continue_proxy(z, op, clean, q, residual, alpha, detail, tensors, 4, row)
        self.assertTrue(torch.equal(delta, tensors['physical']))
        self.assertEqual(row['stop'], 'scalar_gradient_degenerate')
        self.assertFalse(row['continuation'])
        with self.assertRaisesRegex(ValueError, 'start proxy differs'):
            depth.continue_proxy(z, op, clean, q, residual, alpha, dict(detail, proxy_final=999.),
                                 tensors, 4, row)

    def test_new_zero_curvature_is_hard_failure(self):
        inputs = geometry()
        op = inputs[1]
        forward = op.H
        calls = 0

        def broken(x):
            nonlocal calls
            calls += 1
            return forward(x) if calls != 9 else torch.zeros_like(x)

        op.H = broken
        original = p0.runtime.repaired.exact_diagonal_with_native_straight_through
        rows = []
        with self.assertRaisesRegex(ValueError, 'curvature must be positive'):
            depth.direction_hook(original, 4, rows, dict.fromkeys(depth.PHYSICAL, 0), lambda *a: None)(
                *inputs, module_counts())
        self.assertEqual(rows[0]['stop'], 'hard_failure')
        self.assertEqual(rows[0]['continuation'][0]['curvature'], 0.)
        self.assertEqual(ev.coverage(rows)['rejected_line_search'], 1)

    def test_target_exact_validation_and_repeat_cost_separated_cpu(self):
        case = dict(task=depth.TASK)
        op = p0.operator(case, 'cpu', size=32)
        x = torch.ones(1, 3, 32, 32)
        ledger = {}
        with ev.validation_counts(op, ledger):
            gate = p0.operator_gate(op, x)
            measurement = op.H(x)
        self.assertEqual(gate['status'], 'passed')
        self.assertEqual(ledger, ev.EXACT_GATE)
        repeat = {}
        p0.sr_repeat_adjoint_gate(op, measurement, repeat)
        self.assertEqual(repeat['costs']['physical_vjp_completed'], 4)
        self.assertEqual(repeat['costs']['physical_backend_forwards'], 4)

    def test_mid_vjp_failure_retains_attempts_and_backend_work(self):
        op = p0.operator(dict(task=depth.TASK), 'cpu', size=32)
        y = torch.ones(1, 3, 8, 8)
        with patch.object(torch.autograd, 'grad', side_effect=RuntimeError('injected VJP failure')), \
             depth.sampling_counts(SyntheticScore(), op) as count:
            with self.assertRaisesRegex(RuntimeError, 'injected VJP'):
                op.transpose(y)
        self.assertEqual(count['base_adjoint_actions'], 1)
        self.assertEqual(count['physical_backend_forwards'], 1)
        self.assertEqual(count['physical_vjp_attempts'], 1)
        self.assertEqual(count['physical_vjp_completed'], 0)

    def test_frozen_replay_limits_and_missing_metrics(self):
        frozen = ev.replay_baseline()
        arms = {arm:dict(metrics=values.copy()) for arm, values in frozen['values'].items()}
        self.assertEqual(ev.replay_gate(arms, frozen)['status'], 'passed')
        for arm in arms:
            for key, limit in ev.REPLAY_LIMITS.items():
                with self.subTest(arm=arm, metric=key):
                    original = arms[arm]['metrics'][key]
                    arms[arm]['metrics'][key] = original + limit*(1 + 1e-6)
                    self.assertEqual(ev.replay_gate(arms, frozen)['status'], 'failed')
                    arms[arm]['metrics'][key] = original
        del arms['K1']['metrics']['lpips']
        self.assertEqual(ev.replay_gate(arms, frozen)['status'], 'failed')

    def toy_image(self, root, quality, *, image_id='00000'):
        case = dict(task=depth.TASK, dataset='imagenet', image_id=image_id, key=f'sr_{image_id}',
                    image_sha256='cpu-fixture', seed=1000, measurement_seed=1000)
        folder = root/'cases'/case['key']
        folder.mkdir(parents=True)
        truth = torch.linspace(-1., 1., 3*32*32).view(1, 3, 32, 32)
        payload, observation, _ = p0.observation(case, truth)
        case['observation'] = observation
        row = dict(case=case, status='running', counts={}, arms={}, trajectory={}, artifacts={}, physical={})
        state = {}
        with patch.object(p0, 'metrics', side_effect=quality):
            runner.sample_case(case, folder, truth, payload, SyntheticScore(), row, state,
                               ev.replay_baseline(), dict(files={}))
        return row

    def test_real_resizer_and_a114_shared_unroll_with_mock_quality(self):
        values = ev.replay_baseline()['values']
        synthetic = [values['scalar'], values['K1'], values['K1'], values['K1']]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            row = self.toy_image(root, synthetic)
            assert rule.read(root/'replay.json')['status'] == 'passed'
            self.assertEqual(tuple(row['arms']), depth.ARMS)
            for arm in ('K2', 'K4'):
                self.assertEqual(row['pairing']['direction_first'][arm]['status'], 'passed')
                self.assertEqual(len(row['trajectory'][arm]), 30)
            total = ev.sum_cost(row['counts'].values(), runner.COUNT_KEYS)
            self.assertEqual(total['forwards'], 390)
            self.assertEqual(total['optimizer_backward_completed'], 13)
            self.assertEqual(total['input_vjp_attempts'], 0)
            self.assertEqual(total['physical_vjp_attempts'], total['base_adjoint_actions'])
            self.assertGreater(total['physical_backend_forwards'], total['base_H_actions'] + total['base_adjoint_actions'])
            self.assertEqual(ev.budgets()['panel_continuation']['base_H_actions'], 4200)
            self.assertEqual(ev.budgets()['panel_continuation']['base_adjoint_actions'], 1800)
            self.assertEqual(set(row['representative_pngs']), {f'00000_{arm}.png' for arm in depth.ARMS})
            from PIL import Image
            import numpy as np
            from utils.metrics import _to_uint8_numpy

            for arm in depth.ARMS:
                output = torch.load(root/'cases/sr_00000'/f'{arm}.pt', weights_only=True)
                with Image.open(root/'representative'/f'00000_{arm}.png') as image:
                    self.assertEqual((image.format, image.mode, image.size), ('PNG', 'RGB', (32, 32)))
                    np.testing.assert_array_equal(np.asarray(image), _to_uint8_numpy(output))

    def test_later_images_leave_no_representative_pngs(self):
        values = ev.replay_baseline()['values']
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.toy_image(root, [values['scalar'], values['K1'], values['K1'], values['K1']], image_id='00001')
            self.assertFalse((root/'representative').exists())

    def test_failed_replay_never_enters_deeper_arms(self):
        values = ev.replay_baseline()['values']
        synthetic = [values['scalar'], dict(values['K1'], psnr=0.)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, 'First-image scalar/K1'):
                self.toy_image(root, synthetic)
            row = rule.read(root/'cases/sr_00000/run.json')
            self.assertEqual(set(row['counts']), {'prefix', 'scalar', 'K1'})
            self.assertEqual(sum(c['forwards'] for c in row['counts'].values()), 330)
            self.assertEqual(rule.read(root/'replay.json')['status'], 'failed')
            self.assertFalse((root/'representative').exists())

    def test_full_panel_joint_gate_and_smallest_depth_lock(self):
        rows = []
        for image_id in ev.PANEL:
            row = dict(case=dict(image_id=image_id, image_sha256='image',
                                 observation=dict(y=dict(sha256='measurement'))),
                       status='complete', arms={}, trajectory={})
            rows.append(row)
            for arm, psnr in zip(depth.ARMS, (20., 20., 20.2, 20.4)):
                row['arms'][arm] = dict(metrics=dict(psnr=psnr, ssim=.5, lpips=.2, raw_mse=.1),
                    observation_mse=.1, accepted=0, relative_l2_vs_k1=0.,
                    timing=dict(synchronized_suffix_seconds=1., method_equivalent_seconds=2.,
                                offline_metric_seconds=.1, scoring_artifact_seconds=.1))
            for arm in depth.DEPTH:
                row['trajectory'][arm] = [dict(parent_attempted=True, accepted=1, continuation=[],
                                                stop='budget_exhausted') for _ in range(depth.STEPS)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            early = ev.report(root, rows[:9], False)
            self.assertIsNone(early['locked_k'])
            self.assertIsNone(early['comparisons']['K2_vs_scalar']['passes_joint_quality'])
            complete = ev.report(root, rows, True)
            self.assertEqual(complete['locked_k'], 2)
            self.assertTrue(complete['comparisons']['K4_vs_scalar']['passes_joint_quality'])
            self.assertEqual(complete['comparisons']['K1_vs_scalar']['psnr_wins'], 0)
            self.assertEqual(len((root/'absolute.csv').read_text().splitlines()), 41)
            self.assertEqual(len((root/'paired.csv').read_text().splitlines()), 51)

    def test_failure_journal_preserves_partial_counts_and_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = argparse.Namespace(root=root, mode='run', parent_run=root/'p0', pin='test')
            rule.write(root/'gate.json', dict(preflight='passed', cpu_preflight_seconds=1.))
            rule.write(root/'status.json', dict(status='preflight_passed'))
            rule.write(root/'resolved_config.json', {})
            rule.write(root/'replay.json', dict(status='passed', arms={'scalar': {'psnr': 23.}}))

            def failure(args, root, cfg, gate, state):
                state.update(phase='suffix_K4', case='test')
                state['rows'].append(dict(case=dict(key='test', image_id='00000', image_sha256='x',
                    observation=dict(y=dict(sha256='y'))), status='failed', arms={}, failed_phase='suffix_K4',
                    counts=dict(K4=dict(forwards=7, forward_attempts=8, calls=[999], physical_vjp_attempts=9,
                                        physical_vjp_completed=8)), trajectory={}))
                raise SystemExit(67)

            with patch.object(runner, 'identity', return_value=dict(commit='test')), \
                 patch.object(runner, 'production', side_effect=failure):
                with self.assertRaises(SystemExit) as result:
                    runner.main(args)
            self.assertEqual(result.exception.code, 67)
            summary = rule.read(root/'SUMMARY.txt')
            self.assertEqual(summary['status'], 'failed')
            self.assertEqual(summary['failed_phase'], 'suffix_K4')
            self.assertEqual(summary['physical_vjp_uncompleted']['sampling'], 1)
            self.assertEqual(summary['sampling_counts']['forward_attempts'], 8)
            self.assertEqual(summary['first_image_replay_status'], 'passed')
            self.assertNotIn('replay', summary)
            self.assertNotIn('traceback', summary)
            self.assertNotIn('calls', summary['partial_sampling_cases'][0]['counts']['K4'])
            self.assertIn('traceback', rule.read(root/'status.json'))
            self.assertIn('arms', rule.read(root/'replay.json'))


if __name__ == '__main__':
    unittest.main()
