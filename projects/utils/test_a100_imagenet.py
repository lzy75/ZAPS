"""CPU tests of A100 with the frozen ImageNet integration and unchanged scalar control."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from modules.zaps_algorithm import build_irregular_timesteps
from utils import a100_imagenet_runtime as method
from utils import diag_a100_imagenet as driver
from utils import diag_a161_paper_table_completion as runner
from utils.test_a161_scalar_anchor import harness


class A100ImageNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sr4_full_shared_prefix_real_ad_and_frozen_scalar(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case, config, _, model = harness('imagenet', 'super_resolution')
            config.update(num_steps=30, schedule=[15, 10, 5], img_size=32, level=3)
            case.update(key='fixture', grid=build_irregular_timesteps(1000, config['schedule']).tolist()[::-1])
            op = driver.runtime.make_operator(case, 'cpu', size=32)
            truth = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(7)) - .5
            clean = op.H(truth)
            y = clean + .05 * torch.randn(clean.shape, generator=torch.Generator().manual_seed(8))
            adapter = driver.A100ImageNetCase(dict(sampler=config), case, None)
            with patch.object(driver.p0, 'metrics', return_value=dict(psnr=1., ssim=.5, lpips=.3, raw_mse=.2)):
                row = driver.p0.sample_case(case, root, truth, dict(y=y, mask=None), model,
                                            dict(effective_measurements=y.numel()), experiment=adapter)
            counts = row['counts']
            self.assertEqual(tuple(counts), driver.PHASES)
            self.assertEqual(sum(c['forwards'] for c in counts.values()), 650)
            self.assertEqual(sum(c['optimizer_backward_completed'] for c in counts.values()), 10)
            self.assertEqual(sum(c['input_vjp_attempts'] for c in counts.values()), 58)
            self.assertEqual(sum(c['input_jvp_attempts'] for c in counts.values()), 58)
            self.assertEqual(len(list(root.glob('prefix.pt'))), 1)
            self.assertTrue(all(r['matched'] for r in row['pairing']['suffix_rng_by_arm'].values()))
            self.assertEqual(row['arms']['scalar']['method_equivalent_forwards'], 300)
            self.assertEqual(row['arms'][driver.DIAG]['method_equivalent_forwards'], 445)
            self.assertEqual(row['arms'][driver.RAY]['method_equivalent_optimizer_backwards'], 9)
            self.assertEqual(counts[driver.DIAG]['calls'], counts[driver.RAY]['calls'])
            self.assertEqual(len(adapter.traces[driver.DIAG]), 30)
            self.assertEqual(counts[driver.DIAG]['physical_backend_forwards'], 270)
            prefix = torch.load(root / 'prefix.pt', weights_only=True)
            untouched, detail = driver.runtime.native.run_suffix(
                model, op, y, case, adapter.native_arm('scalar'), prefix, config=config)
            self.assertTrue(torch.equal(untouched, adapter.outputs['scalar']))
            self.assertEqual(detail['trace'], adapter.traces['scalar'])
            wrong = copy.deepcopy(counts[driver.DIAG])
            wrong['audited_response_grad_completed'] -= 1
            with self.assertRaisesRegex(ValueError, 'suffix ledger differs'):
                adapter.verify_suffix(driver.DIAG, adapter.traces[driver.DIAG], wrong,
                                      dict(effective_measurements=y.numel()))

    def test_checkpoint_patch_requires_exact_approved_file_and_restores(self):
        from DPS.guided_diffusion import nn
        from types import ModuleType

        namespace = ModuleType('fixture_model')
        namespace.__dict__.update(torch=torch, checkpoint=nn.checkpoint)
        exec('class Layer(torch.nn.Module):\n    def forward(self, x):\n        return checkpoint(self.core, (x,), (), True)\n    def core(self, x):\n        return x.square()\n',
             namespace.__dict__)
        layer = namespace.Layer()
        with self.assertRaisesRegex(ValueError, 'fingerprinted checkpoint'):
            method.guided_checkpoint_scope('/tmp/wrong/nn.py', layer)
        scope = method.guided_checkpoint_scope(nn.__file__, layer)
        x = torch.tensor([2.])
        with scope(layer) as patched:
            self.assertEqual(patched, 1)
            primal, grad = torch.func.jvp(layer, (x,), (torch.ones_like(x),))
        self.assertTrue(torch.equal(primal, x.square()))
        self.assertTrue(torch.equal(grad, 2 * x))
        self.assertIs(namespace.checkpoint, nn.checkpoint)

        # Exercise the original A100 probe's real return schema and checkpoint VJP.
        digest = driver.paired.file_id(nn.__file__)['sha256']
        config = dict(model_library={'guided_diffusion.nn': {'path': nn.__file__, 'sha256': digest}},
                      cells=[dict(cases=[dict(grid=[999] * 30)])])
        wrapper = SimpleNamespace(model=layer, device='cpu', alphas_cumprod=torch.full((1000,), .5),
                                  _predict_eps=lambda value, _t: layer(value))
        with tempfile.TemporaryDirectory() as temp:
            gates = {}
            with driver.target_model(wrapper, config, gates, Path(temp)):
                self.assertTrue(gates['a100_true_checkpoint']['passed'])
            self.assertEqual(gates['a100_true_checkpoint']['probe_JVP'], 1)
            self.assertIs(namespace.checkpoint, nn.checkpoint)

    def test_stage_reference_and_empty_failure_report(self):
        self.assertEqual((driver.TOTAL_F, driver.TOTAL_B, driver.TOTAL_AD), (6500, 100, 580))
        self.assertEqual(driver.paired.file_id(driver.REFERENCE, driver.REFERENCE_SHA)['sha256'],
                         driver.REFERENCE_SHA)
        with patch('sys.argv', ['entry', 'a100-imagenet', 'preflight', '--root', '/tmp/check',
                                '--preset', 'imagenet-sr']):
            self.assertEqual(runner.parser().parse_args().stage, 'a100-imagenet')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            driver.summarize(root, dict(status='incomplete', error='fixture'), [], {})
            self.assertIn('fixture', (root / 'SUMMARY.txt').read_text())
            self.assertTrue((root / 'paired_per_image.csv').is_file())

    def test_qualified_target_probe_dispatch_and_cleanup(self):
        config = dict(model_library={'guided_diffusion.nn': {'path': str(driver.REFERENCE),
                                                            'sha256': driver.REFERENCE_SHA}},
                      cells=[dict(cases=[dict(grid=[999] * 30)])])
        with tempfile.TemporaryDirectory() as temp:
            gates = {}
            root = Path(temp)
            sentinel = object()
            model = SimpleNamespace(model=object())
            original = method.response.forward_ad_checkpoint_scope
            with patch.object(method, 'guided_checkpoint_scope', return_value=sentinel), \
                 patch.object(method.response, 'checkpoint_probe', return_value=dict(
                     passed=True, primal_relative_error=0.,
                     adjoint_relative_error=0.)):
                with driver.target_model(model, config, gates, root):
                    self.assertIs(method.response.forward_ad_checkpoint_scope, sentinel)
                self.assertIs(method.response.forward_ad_checkpoint_scope, original)
            self.assertEqual(gates['a100_true_checkpoint']['status'], 'passed')


if __name__ == '__main__':
    unittest.main()
