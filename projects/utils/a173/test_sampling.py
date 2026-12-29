"""CPU-only tests with the A160/A161 synthetic networks and real sampling loops."""
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from modules.wavelet import OrthogonalDWT2D
from utils import test_a160_multimodel_multitask_main as tiny
from utils.test_a161_imagenet import SyntheticScore
from . import plan, runtime as r
from .records import validate


class CpuLoops(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_manifest_and_budget(self):
        expected = [(160,480,57600), (80,200,20000), (80,200,200000),
                    (80,400,33600), (80,720,43200)]
        for batch, target in zip(plan.BATCHES, expected):
            items = list(plan.matrix(batch))
            summary = plan.totals(items)
            self.assertEqual((len(items), summary['arms'], summary['actual_F']), target)
            for cell in {c['cell'] for c in items}:
                group = [c for c in items if c['cell'] == cell]
                self.assertEqual(len({c['image_sha256'] for c in group}), 20)
                self.assertEqual(sum(c['representative'] for c in group), 1)

    def test_controller_and_mad(self):
        y = np.random.default_rng(132).normal(0, .1, (1,3,256,256))
        estimate = plan.mad(y)
        self.assertAlmostEqual(estimate['value'], .1, delta=.003)
        self.assertEqual([round(plan.sigma_used(a,.1), 3) for a in plan.RATIOS],
                         [.05, .08, .1, .12, .15])
        with self.assertRaises(ValueError):
            plan.mad(y*0)

    def test_true_sigma_replay_and_shared_noise(self):
        x = torch.ones(1, 3, 256, 256)*.4
        results = []
        for c in list(plan.matrix('P2'))[0:40:20]:
            op, y, meta = r.observe(c, x, 'cpu', None)
            results.append(meta)
            self.assertTrue(torch.equal(y['y'], r.rt.observe(op, x, c)))
        self.assertNotEqual(results[0]['y'], results[1]['y'])
        self.assertEqual(results[0]['standard_noise'], results[1]['standard_noise'])

    def test_registered_all_depths_and_bias_forks(self):
        model = SyntheticScore()
        model.sqrt_alphas_cumprod = model.alphas_cumprod.sqrt()
        model.sqrt_one_minus_alphas_cumprod = (1-model.alphas_cumprod).sqrt()
        x = torch.linspace(-.4, .4, 3*32*32).reshape(1,3,32,32)
        normal = torch.randn(x.shape, generator=torch.Generator().manual_seed(173))
        scores = dict(psnr=24., ssim=.6, lpips=.2, raw_mse=.04)
        original = r.sampler

        def small(case):
            return dict(original(case), img_size=32)
        def build(host, case, device, kernel):
            return r.p0.runtime.make_operator(case, device, size=32, kernel=kernel)
        def observe(case, truth, device, kernel):
            op = r.Fork(case, None).operator(case, device, size=32)
            clean = op.H(truth)
            noise = normal[:, :, :clean.size(2), :clean.size(3)]
            y = clean + case['sigma']*noise
            mask = r.rt.mask_of(op)
            n = y.numel() if mask is None else int(mask.sum())*3
            return op, dict(y=y, mask=mask, standard_noise=noise), dict(effective_measurements=n, y=r.TENSOR(y),
                generation_device='cpu', **{k:case[k] for k in ('key','measurement_protocol',
                    'image_sha256','seed','measurement_seed','sigma')},
                standard_noise=r.TENSOR(noise), mask=r.rt.masked_identity(mask),
                observed_noise_rms=case['sigma'])
        with patch.object(r, 'observe', observe), patch.object(r, 'sampler', small), \
             patch.object(r.rt.parent, 'operator', build), patch.object(r.p0,'metrics',return_value=scores), \
             patch.object(r,'mad',return_value={'value':.101}), redirect_stdout(io.StringIO()):
            for batch, n in [('P0',40), ('P0',60), ('P0',120), ('P0',140), ('P2',0), ('P2',20),
                             ('P3',0), ('P3',40), ('P3',60)]:
                case = list(plan.matrix(batch))[n]
                with self.subTest(batch=batch, n=n), TemporaryDirectory() as d:
                    result = r.sample(case, model, None, x, None, None, Path(d))
                    validate(dict(result, case=case, protocol='test'),case,'test')
                    self.assertEqual(len(list(Path(d).glob('representative/*.png'))), len(case['arms'])+2)
                    if 'MAD' in case['arms']:
                        self.assertEqual(result['arms']['MAD']['sigma_hat'], .101)
                        self.assertIsNone(result['arms']['OFF']['sigma_hat'])

    def test_native_feedback_isolation(self):
        original = r.rt.shrink.select
        with self.assertRaises(ValueError), r.selector(True, 2):
            r.rt.shrink.select(1.,1.,1.,32,.05)
        self.assertIs(r.rt.shrink.select, original)

    def test_native_paired_full_chains(self):
        model, wave = tiny.TinyModel(), OrthogonalDWT2D(wave='db4',level=1)
        truth = torch.linspace(-.17,.13,192).reshape(1,3,8,8)
        schedule = tiny.protocol.cpu_pigdm_schedule()
        kernel = np.array([[0.,.1,0.],[.25,.3,.1],[0.,.25,0.]], dtype=np.float32)
        quality = dict(quality=dict(psnr=20.,ssim=.7,lpips=.2))
        with r.rt.native.dps_reference_scope(), patch.object(r.rt.parent,'operator',tiny.tiny_operator), \
             patch.object(r.rt.native_adapter('pigdm','motion_deblur'),'original_diffusion',return_value=schedule), \
             patch.object(r.rt.a154.bridge,'output_metrics',return_value=quality), \
             patch.object(torch.cuda,'synchronize',return_value=None), redirect_stderr(io.StringIO()):
            for batch in ['P1P','P1D']:
                for n in range(0,80,20):
                    case = list(plan.matrix(batch))[n]
                    host, task = case['host'],case['task']
                    cfg = tiny.config(host,task,[case])
                    psf = kernel if n < 40 else None
                    op = tiny.tiny_operator(host,case,'cpu',psf)
                    payload = dict(y=r.rt.observe(op,truth,case),mask=r.rt.mask_of(op))
                    payload['standard_noise'] = (payload['y'] - op.H(truth))/case['sigma']
                    meta = dict(y=r.TENSOR(payload['y']), mask=r.rt.masked_identity(payload['mask']))
                    with self.subTest(host=host,task=task), TemporaryDirectory() as d:
                        arms, pairing, _ = r.native_pair(case,model,wave,cfg,op,truth,payload,meta,psf,Path(d))
                        self.assertEqual(set(arms),set(case['arms']))
                        self.assertTrue(pairing['entry'])
                        for arm,m in arms.items():
                            self.assertEqual(m['counts']['forwards'],plan.BUDGETS[host][0])
                            self.assertEqual(m['counts']['selector_steps'],0 if arm=='BASE' else len(cfg['grid']))
