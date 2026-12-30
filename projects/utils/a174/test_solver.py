"""CPU tests against dense answers and the four real ImageNet operators."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase

import torch

from modules.wavelet import OrthogonalDWT2D
from modules.zaps_algorithm import ddpm_posterior_step
from utils import a161_imagenet as old
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from . import solver, diagnostics as diag


class Numerical(TestCase):
    def setUp(self):
        self.wave = SimpleNamespace(analysis=lambda x:x, synthesis=lambda x:x)
        self.matrix = torch.tensor([[1.,.2],[.7,-.3],[0.,.4]])
        self.r = torch.tensor([.6,-.3,.2])
        self.d = torch.tensor([.15,.25])
        self.op = SimpleNamespace(H=lambda x:self.matrix@x, transpose=lambda y:self.matrix.T@y)

    def solve(self):
        return solver.solve(self.op, self.wave, self.d, self.r, .4, .05, Counter())

    def test_dense_exact_nonisotropic_two_modes(self):
        h, point = self.solve()
        p = 1+.6*self.d.double()
        cov = torch.diag(.6*p/p.mean())
        a = self.matrix.double()
        exact = torch.linalg.solve(a.T@a+.05**2*torch.linalg.inv(cov), a.T@self.r.double())
        self.assertTrue(torch.allclose(h.double(), exact, atol=2e-6))
        self.assertEqual(point['updates'], 2)
        self.assertLess(point['normal_relative'], 2e-6)
        self.assertEqual(point['objective'], sorted(point['objective'], reverse=True))
        self.assertAlmostEqual(point['objective'][-1], float(
            ((a@h.double()-self.r).square().sum()+.05**2*(h.double().square()/cov.diag()).sum())/2), places=6)

    def test_zero_A_or_rhs(self):
        for target in (self.r, self.matrix):
            target.zero_()
            h, p = self.solve()
            self.assertEqual(p['updates'], 0)
            self.assertEqual(p['stop'], 'zero_or_tiny_normal_residual')
            self.assertEqual(float(h.norm()), 0.)
            self.r.fill_(1.)

    def test_tiny_positive_denominator(self):
        self.matrix.mul_(1e-11)
        h, p = self.solve()
        self.assertEqual(p['stop'], 'tiny_positive_curvature')
        self.assertEqual(float(h.norm()), 0.)
        self.assertGreater(p['rhs2'], solver.TINY)

    def test_bad_metric_adjoint_descent_and_nonfinite(self):
        self.op.transpose = lambda y: -self.matrix.T@y
        with self.assertRaisesRegex(ValueError, 'SPD'):
            self.solve()
        for value in (-10., float('nan')):
            self.d.fill_(value)
            with self.assertRaisesRegex(ValueError, 'P is not SPD'):
                self.solve()
        with self.assertRaisesRegex(ValueError, 'increased'):
            solver.descent(5., 5.01)

    def test_skip_coefficient_same_innovation_and_endpoint(self):
        ab = (1-torch.linspace(.0001,.02,1000)).cumprod(0)
        grid = old.protocol.grid()[::-1]
        x, m, h = torch.randn(3, 1,3,8,8)
        for t,s in zip(grid, grid[1:]+[-1]):
            state = torch.get_rng_state()
            value = ddpm_posterior_step(x,m,t,s,ab,eta=1.)+solver.coefficient(ab,t,s)*h
            after = torch.get_rng_state()
            torch.set_rng_state(state)
            ref = ddpm_posterior_step(x,m+h,t,s,ab,eta=1.)
            self.assertTrue(torch.equal(after, torch.get_rng_state()))
            self.assertTrue(torch.allclose(value,ref,atol=1e-6))
        self.assertEqual(float(solver.coefficient(ab,0,-1)), 1.)

    def test_physical_operators_and_effective_mask(self):
        x = torch.randn(1,3,32,32,generator=torch.Generator().manual_seed(174))
        wave = OrthogonalDWT2D(level=3)
        for task in ('super_resolution','gaussian_deblur','inpainting','motion_deblur'):
            with self.subTest(task=task):
                op = old.operator(dict(task=task,mask_seed=10),'cpu', size=32,
                                  kernel=original_motion_kernel(0))
                r, d = op.H(x), torch.full_like(x[0], .2)
                counts = Counter()
                h, p = solver.solve(op,wave,d,r,.4,.05,counts)
                self.assertLess(p['objective'][-1],p['objective'][0])
                self.assertLessEqual(counts['module_adjoint_actions'],3)
                self.assertLessEqual(counts['module_dwt_synthesis'],6)
                if task=='inpainting':
                    bad = r + 99*(1-op._mask_cache)
                    h2, _ = solver.solve(op,wave,d,bad,.4,.05,Counter())
                    self.assertTrue(torch.allclose(h,r*(.6/.6025),atol=4e-6))
                    self.assertTrue(torch.equal(h,h2))
                    self.assertEqual(p['measurements'],3*int(op._mask_cache.sum()))

    def test_full_size_terminal_physics(self):
        x = torch.randn(1,3,256,256,generator=torch.Generator().manual_seed(174))
        for task in ('super_resolution','motion_deblur'):
            op = old.operator(dict(task=task),'cpu',kernel=original_motion_kernel(0)).double()
            project = (diag.sr_projection if task=='super_resolution' else diag.motion_projection)(op,256)
            y, strong, weak, report = project(x.double())
            self.assertLess(abs(solver.dot(strong,weak))/x.numel(),1e-10)
            if task=='super_resolution':
                self.assertEqual(report['rank_per_channel'],4096)
                self.assertLess(report['relative_A_null'],1e-10)
                self.assertTrue(torch.allclose(y,op.H(strong),atol=1e-10))
            else:
                self.assertIn('rank unknown',report['kind'])
                self.assertLess(report['fft_check'],1e-10)
                self.assertLessEqual(report['weak_response_ratio'], .05)
                self.assertTrue(report['weak_normal_residuals'])
