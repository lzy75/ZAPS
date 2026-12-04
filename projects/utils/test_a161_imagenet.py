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
