"""CPU regression gates for A161 using the real operators and original A114 loop."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from utils import a161_imagenet as p0
from utils import diag_a161_paper_table_completion as runner


class SyntheticScore:
    """No weights or CUDA. Calls exercise the real ZAPS unroll and counters."""

    def __init__(self):
        self.device = 'cpu'
        self.num_steps = 1000
        self.model = torch.nn.Module()
        self.model.forward = lambda x, t: .025 * x
        self.alphas_cumprod = (1-torch.linspace(.0001, .02, 1000)).cumprod(0)

    def _predict_eps(self, x, t):
        return self.model(x, t)


def simulated_partial_production(_args, root, cfg, _gates, execution):
    """Write one qualified image and an attempted second image, then fail."""
    case = dict(task='super_resolution', key='sr_first', image_id='00000', image_sha256='image',
                observation=dict(y=dict(sha256='observation')))
    quality = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.1)
    arms = {arm:dict(metrics=quality, accepted_direction_steps=0, metric_seconds=1.,
                     method_equivalent_seconds=2., suffix_seconds=1.) for arm in p0.ARMS}
    first = dict(case=case, arms=arms, status='complete', counts=dict(all=dict(
        forwards=360, forward_attempts=360, optimizer_backward_attempts=12,
        optimizer_backward_completed=12, physical_vjp_attempts=390, physical_vjp_completed=390)))
    p0.protocol.write(root/'cases/sr_first/run.json', first)
    execution['rows'].append(first)
    runner.p0_report(root, cfg, execution['rows'])
    second = dict(case=dict(case, key='sr_second', image_id='00001'), status='failed',
                  counts=dict(prefix=dict(forwards=7, forward_attempts=8, physical_vjp_attempts=7)))
    p0.protocol.write(root/'cases/sr_second/run.json', second)
    execution.update(operation='reconstruct_case', active_case='sr_second', failed_row=second)
    raise RuntimeError('simulated failure after one completed case')


class ImageNetTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_archive_regression(self):
        identity, report = p0.archived_regression()
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['forwards'], 0)
        self.assertEqual(len(identity['images']), 10)

    def test_mismatched_asset_digest_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'fake.png'
            path.write_bytes(b'wrong asset')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                p0.file_id(path, 'f'*64)

    def test_full_size_operator_identity_and_separate_seeds(self):
        truth = torch.linspace(-1, 1, 3*256*256).view(1,3,256,256)
        for task, noise in p0.SEED_OFFSETS.items():
            with self.subTest(task=task):
                case = dict(task=task, measurement_seed=noise, mask_seed=2001000)
                payload, recorded, gate = p0.observation(case, truth)
                changed, _, _ = p0.observation(dict(case, measurement_seed=noise+1), truth)
                self.assertEqual(gate['status'], 'passed')
                self.assertFalse(torch.equal(payload['y'], changed['y']))
                if task == 'inpainting':
                    torch.testing.assert_close(payload['mask'], changed['mask'], rtol=0, atol=0)
                    self.assertEqual(recorded['effective_measurements'], int(payload['mask'].sum())*3)
                    active = payload['mask'].bool().expand_as(truth)
                    self.assertTrue(torch.count_nonzero(payload['y'][~active]))
                else:
                    self.assertEqual(recorded['effective_measurements'], 3*64*64)
                    self.assertEqual(gate['explicit_physical_vjp'], 4)

    def test_legacy_bicubic_backprojection_fails_exact_gate(self):
        import torch.nn.functional as F
        case = dict(task='super_resolution')
        op = p0.operator(case, 'cpu', size=32)
        op.transpose = lambda y: F.interpolate(y, scale_factor=4, mode='bicubic', align_corners=False)
        with self.assertRaisesRegex(ValueError, 'Exact adjoint gate failed'):
            p0.operator_gate(op, torch.zeros(1,3,32,32))

    def test_controller_rejects_changed_original_objective(self):
        identity, _ = p0.archived_regression()
        first = identity['replay_probes']['gaussian_deblur']['arms'][p0.ARMS[1]]['first_step']
        with self.assertRaisesRegex(ValueError, 'original shrinkage'):
            p0.verify_trace(p0.ARMS[1], [dict(first, next_t=-1, scalar=dict(first['scalar'], weight=1.))],
                            [999], 3*256*256)

    def test_sr_initial_gram_bounds_are_scale_aware_and_keep_branches_exact(self):
        from utils.noise_signal_shrink import select

        m = 3*64*64
        initial = select(200., 900., 100., m, p0.SIGMA)
        tiny = select(200.00008, 900.00015, 99.99998, m, p0.SIGMA)
        result = p0.sr_first_gram_pair(initial, tiny, m)
        self.assertEqual(result['status'], 'passed')
        self.assertGreater(result['fields']['gamma']['absolute_difference'], 0.)
        self.assertGreater(result['fields']['residual_response_dot']['absolute_tolerance'],
                           result['fields']['residual_response_dot']['absolute_difference'])
        drift = p0.sr_first_gram_pair(initial, select(200.01, 900.03, 100., m, p0.SIGMA), m)
        self.assertEqual(drift['status'], 'failed')
        self.assertFalse(drift['fields']['residual_energy']['passed'])
        positive = select(1e-8, 900., 100., m, p0.SIGMA)
        negative = select(-1e-8, 900., 100., m, p0.SIGMA)
        mismatch = p0.sr_first_gram_pair(positive, negative, m)
        self.assertEqual(mismatch['status'], 'failed')
        self.assertIn('residual_response_dot_positive', mismatch['discrete_mismatches'])
        different_m = p0.sr_first_gram_pair(initial, dict(initial, noise_energy=1.), m)
        self.assertIn('noise_energy', different_m['discrete_mismatches'])
        self.assertEqual(different_m['status'], 'failed')

    def test_repeat_adjoint_records_cost_and_refuses_large_drift(self):
        op = p0.operator(dict(task='super_resolution'), 'cpu', size=32)
        residual = torch.linspace(-1, 1, 3*8*8).view(1,3,8,8)
        report = {}
        p0.sr_repeat_adjoint_gate(op, residual, report)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(len(report['pairs']), 6)
        self.assertEqual(report['costs']['physical_vjp_completed'], 4)
        self.assertEqual(report['costs']['physical_backend_forwards'], 4)
        self.assertEqual(report['costs']['score_input_vjp'], 0)

        original = op.transpose
        calls = iter((1., 1., 1.01, 1.))
        with patch.object(op, 'transpose', lambda val: original(val)*next(calls)):
            with self.assertRaisesRegex(ValueError, 'Repeated SR adjoint drift'):
                p0.sr_repeat_adjoint_gate(op, residual, report)
        self.assertEqual(report['status'], 'failed')
        self.assertGreater(report['maximum_relative_l2'], report['relative_tolerance'])
        self.assertEqual(report['costs']['physical_vjp_completed'], 4)

    def test_partial_failure_writes_terminal_summary_without_losing_progress(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'p0'
            identity = dict(commit='test')
            p0.protocol.write(root/'status.json', dict(status='preflight_passed'))
            p0.protocol.write(root/'gate.json', dict(preflight='passed'))
            p0.protocol.write(root/'resolved_config.json', dict(code=identity, clock_scope='test',
                             sources=dict(archived_run='archive')))
            with patch('sys.argv', ['entry','p0','run','--root',folder]), \
                    patch.object(runner, 'code_identity', return_value=identity), \
                    patch.object(runner, 'production_p0', simulated_partial_production):
                with self.assertRaisesRegex(RuntimeError, 'simulated failure after one completed case'):
                    runner.main()
            summary = p0.protocol.read(root/'SUMMARY.txt')
            self.assertEqual(summary, p0.protocol.read(root/'summary.json'))
            self.assertEqual(summary['status'], 'failed')
            self.assertEqual(summary['phase'], 'run')
            self.assertIn('simulated failure', summary['error'])
            self.assertEqual(summary['completed_cases'], 1)
            self.assertEqual(summary['planned_cases'], 20)
            self.assertEqual(summary['failed_case'], 'sr_second')
            self.assertEqual(summary['counts']['forward_attempts'], 360)
            self.assertEqual(summary['cumulative_attempt_counts']['forward_attempts'], 368)
            self.assertEqual(summary['cumulative_attempt_counts']['physical_vjp_attempts'], 397)
            self.assertEqual(p0.protocol.read(root/'progress.json')['status'], 'running')
            self.assertEqual(p0.protocol.read(root/'cases/sr_first/run.json')['status'], 'complete')
            self.assertEqual(p0.protocol.read(root/'cases/sr_second/run.json')['status'], 'failed')
            self.assertTrue((root/'paired.csv').is_file())

    def test_real_a114_cpu_unroll_on_both_operators(self):
        for task, seed in p0.SEED_OFFSETS.items():
            with self.subTest(task=task), tempfile.TemporaryDirectory() as folder:
                truth = torch.linspace(-1, 1, 3*32*32).view(1,3,32,32)
                case = dict(task=task, seed=1000, measurement_seed=seed, mask_seed=2001000,
                            key=f'toy_{task}')
                # Production noise and mask statistics use the full 256x256 grid.
                op = p0.operator(case, 'cpu', size=32)
                mask = getattr(op, '_mask_cache', None)
                clean = op.H(truth)
                noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed))
                obs = dict(effective_measurements=clean.numel() if mask is None else int(mask.sum())*3)
                calls = []
                def finite_test_metric(out, gt):
                    calls.append(out)
                    self.assertTrue(torch.isfinite(out).all())
                    return dict(psnr=20., ssim=.5, lpips=.2, raw_mse=float((out-gt).square().mean()))
                with patch.object(p0, 'metrics', finite_test_metric):
                    row = p0.sample_case(case, Path(folder), truth, dict(y=clean+.05*noise, mask=mask),
                                         SyntheticScore(), obs)
                self.assertEqual(row['status'], 'complete')
                self.assertEqual(len(calls), 3)
                self.assertEqual(sum(c['forwards'] for c in row['counts'].values()), 360)
                self.assertEqual(sum(c['optimizer_backward_completed'] for c in row['counts'].values()), 12)
                self.assertEqual(sum(c['input_vjp_attempts'] for c in row['counts'].values()), 0)
                if task == 'super_resolution':
                    self.assertGreater(row['counts']['prefix']['physical_vjp_completed'], 0)
                    self.assertEqual(row['pairing']['sr_first_gram']['status'], 'passed')
                else:
                    self.assertEqual(row['counts']['prefix']['physical_vjp_completed'], 0)
                self.assertGreater(row['arms'][p0.ARMS[2]]['accepted_direction_steps'], 0)

    def test_finite_negative_results_can_enter_paper_table(self):
        pairs = [dict(image_id=str(i), psnr=.4, ssim=.01, lpips=.01, raw_mse=-.01) for i in range(10)]
        self.assertFalse(runner.qualify(pairs)['passes_joint_quality'])
        self.assertEqual(runner.qualify(pairs)['psnr_wins'], 10)
        pairs[0]['lpips'] = -.11
        self.assertTrue(runner.qualify(pairs)['passes_joint_quality'])
        self.assertFalse(runner.qualify(pairs[:-1])['passes_joint_quality'])
