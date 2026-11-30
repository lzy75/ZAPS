"""Regression gates for continuing the original ZAPS diagonal after K=1."""
import unittest
from types import SimpleNamespace

import torch

from utils import diag_a153_depth_transfer as trial


class ZapsDepthTests(unittest.TestCase):
    def fixture(self):
        weights = torch.tensor([.2,.45,1.,1.6]).view(1,1,2,2)
        op = SimpleNamespace(H=lambda x:weights*x, transpose=lambda x:weights*x)
        wave = SimpleNamespace(analysis=lambda x:x, synthesis=lambda x:x)
        z = SimpleNamespace(dwt=wave)
        q = torch.tensor([1.,1.,1.,0.]).view(1,1,2,2).requires_grad_()
        clean = torch.zeros_like(q)
        residual = torch.tensor([1.,.7,2.,1.]).view_as(q)
        return z,op,clean,q,residual,torch.tensor(1.),.05

    def run_depth(self, inputs, depth):
        counts = dict(module_dwt_analysis=0,module_dwt_synthesis=0,module_adjoint_actions=0)
        trace = []
        output,info,_ = trial.zaps_extended(
            trial.zaps.repaired.exact_diagonal_with_native_straight_through,
            *inputs,counts,depth,trace)
        return output,info,trace[0]

    def test_k1_preserves_native_result(self):
        inputs = self.fixture()
        count = dict(module_dwt_analysis=0,module_dwt_synthesis=0,module_adjoint_actions=0)
        original,_,_ = trial.zaps.repaired.exact_diagonal_with_native_straight_through(*inputs,count)
        first,_,trace = self.run_depth(inputs,1)
        self.assertTrue(torch.equal(first,original))
        self.assertEqual(trace['updates'],1)

    def test_deeper_step_respects_support_and_native_gradient(self):
        inputs = self.fixture()
        _,op,_,q,residual,_,_ = inputs
        first,detail,_ = self.run_depth(inputs,1)
        deep,_,trace = self.run_depth(inputs,4)
        goal = detail['scalar']['weight']*residual
        self.assertLess(float((op.H(deep)-goal).square().mean()),
                        float((op.H(first)-goal).square().mean()))
        self.assertLessEqual(trace['updates'],4)
        self.assertEqual(float(deep.flatten()[-1]),0.)
        torch.testing.assert_close(torch.autograd.grad(deep.sum(),q)[0],torch.ones_like(q))


if __name__ == '__main__':
    unittest.main()
