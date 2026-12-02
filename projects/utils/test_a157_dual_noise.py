"""CPU coverage for A157 observation provenance and the four production sampler cells."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils import diag_a157_dual_noise as a157
from utils.test_a156_frozen_strong_scalar_2x2 import measured

ev, rt, files = a157.ev, a157.rt, a157.files


def reference_case(task):
    return dict(task=task, image_id='00020', seed=1020, measurement_seed=1020,
                key=f'{task}_00020_n050_s1020', sigma=.05, image='fixture.png')


class A157Tests(unittest.TestCase):
    def test_new_measurements_distinguish_and_authenticate_reference(self):
        import torch

        case = reference_case('gaussian_deblur')
        clean = torch.linspace(-1., 1., 3 * 256 * 256).reshape(1, 3, 256, 256)
        old_noise = a157.standard_noise(clean, case['measurement_seed'])
        old_y = clean + .05 * old_noise
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            audit = {}
            self.assertIsNone(a157.load_reference_observation(folder, case, audit))
            self.assertEqual(audit['status'], 'unavailable')
            path = folder / 'observation.pt'
            torch.save(dict(y=old_y, mask=None), path)
            record = dict(case=case, status='complete', artifacts={path.name: files.digest(path)})
            files.write(folder / 'run.json', record)
            archived = a157.load_reference_observation(folder, case, audit)
            self.assertEqual(audit['status'], 'verified')
            self.assertFalse(audit['used_for_sampling'])
            self.assertEqual(audit['tensor'], rt.tensor_id(old_y))
            new = [a157.new_case(case, level) for level in a157.LEVELS]
            self.assertEqual(new[0]['measurement_seed'], new[1]['measurement_seed'])
            self.assertNotEqual(new[0]['measurement_seed'], case['measurement_seed'])
            normal = a157.standard_noise(clean, new[0]['measurement_seed'])
            results = [a157.measurement(clean, normal, c['sigma'], archived) for c in new]
            self.assertNotEqual(results[0][1]['observation_tensor'], results[1][1]['observation_tensor'])
            self.assertAlmostEqual(results[1][1]['measured_noise_rms'] / results[0][1]['measured_noise_rms'], 4., 5)
            with self.assertRaisesRegex(ValueError, 'equals the old A154 observation'):
                a157.measurement(clean, normal, new[0]['sigma'], results[0][0])
            record['case'] = dict(case, sigma=.1)
            files.write(folder / 'run.json', record)
            with self.assertRaisesRegex(ValueError, 'provenance differs'):
                a157.load_reference_observation(folder, case, audit)

    def test_four_native_cells_and_partial_report(self):
        import torch
        from modules.diffusion_model import BaseDiffusionModel, _precompute_diffusion_params
        from modules import main_single

        class TinyNetwork(torch.nn.Module):
            def forward(self, x, timestep):
                return .01 * x + timestep.reshape(-1, 1, 1, 1) * 1e-5

        class TinyDiffusion:
            device, num_steps = 'cpu', 1000
            model = TinyNetwork()
            alphas_cumprod = _precompute_diffusion_params()['alphas_cumprod']
            _predict_eps = BaseDiffusionModel._predict_eps

        setup = rt.runtime.rules.configuration
        truth = torch.linspace(-1., 1., 3 * 16 * 16).reshape(1, 3, 16, 16)
        motion = torch.zeros(61, 61)
        motion[30, 30], motion[30, 31] = .75, .25
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            torch.optim.Adam([torch.zeros((), device='cpu', requires_grad=True)])
            with tempfile.TemporaryDirectory() as temporary, \
                    patch.object(rt.runtime.rules, 'configuration', lambda task: setup(task, size=16)), \
                    patch.object(rt.a154, 'scored', measured), \
                    patch.object(ev, 'IDS', ('00020',)), \
                    patch.object(main_single, 'load_image_as_tensor', return_value=truth), \
                    patch.object(a157, 'geometry', return_value={'passed': True}):
                root = Path(temporary)
                run = a157.Run(root, root / 'parent', None)
                run.config['environment'] = dict(device={'name': 'test CPU'})
                grid = rt.panel.schedule('zaps')[0]
                configs = {task: dict(grid=grid, cases=[reference_case(task)]) for task in ev.TASKS}
                kernels = dict(gaussian_deblur=None, motion_deblur=motion.numpy())
                prepared = run.prepare_inputs(configs, kernels, 'cpu')
                run.formal(TinyDiffusion(), configs, kernels, prepared)
                initial = set()
                for task, level in a157.CELLS:
                    case = a157.new_case(reference_case(task), level)
                    evidence = run.gate['tasks'][task]['cases'][case['key']]['evidence']
                    state = files.read(root / 'cases' / task / case['key'] / 'run.json')
                    self.assertEqual(state['actual_model_cost'], a157.CASE_COST)
                    self.assertEqual(state['observation_tensor'], evidence['observation_tensor'])
                    initial.add(state['prefix']['initial']['sha256'])
                    for arm in rt.ARMS:
                        self.assertEqual(state['arms'][arm]['source'], 'A157')
                        self.assertEqual(state['arms'][arm]['entry_rng'], state['prefix']['entry_rng'])
                        trace = files.read(Path(state['arms'][arm]['trace']['path']))['trace']
                        self.assertEqual([step['sigma'] for step in trace], [case['sigma']] * 30)
                        if arm.startswith('one_'):
                            self.assertEqual([step['omega'] for step in trace], [1.] * 30)
                self.assertEqual(len(initial), 1)
                run.status.update(status='failed', error='fixture intentionally stops at 1/10 per cell')
                run.finish()
                summary = files.read(root / 'summary.json')
                self.assertEqual(len(summary['groups']), 4)
                self.assertEqual(summary['cost_by_stage']['formal']['counts']['forwards'], 1560)
                self.assertTrue(all(c['decision'] == 'gate_failed' and c['images'] == 1
                                    for c in summary['groups'].values()))
                self.assertIn('sigma', (root / 'paired_per_image.csv').read_text())
                self.assertIn('worst=00020', (root / 'SUMMARY.txt').read_text())
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
