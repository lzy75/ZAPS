"""CPU contract checks using the real A154 sampler and tiny Torch tensors."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils import diag_a156_frozen_strong_scalar_2x2 as a156

ev, rt, files = a156.ev, a156.rt, a156.files


def measured(output, truth, seconds, status, _host, trace):
    raw = float((output - truth).double().square().mean())
    return dict(quality=dict(psnr=20. - raw, ssim=.5, lpips=raw), raw_mse=raw, full_seconds=seconds,
                timing_status=status, method_nfe=300, input_vjp=0,
                physical_updates=sum(row['updates'] for row in trace))


class A156Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        import torch
        torch.set_num_threads(cls.previous_threads)

    def test_select_degeneracy_and_original_equivalence(self):
        for data in ((6., 9., 4., 100, .05), (-6., 9., 4., 100, .05), (0., 9., 0., 100, .05),
                     (0., 0., 4., 100, .05), (1., 1., 1., 900, .05)):
            original = rt.ORIGINAL_SELECT(*data)
            self.assertEqual(rt.select_target('original', *data), original)
            unshrunk = rt.select_target('one', *data)
            self.assertEqual(unshrunk['weight'], 1.)
            self.assertEqual(unshrunk['resolved'], original['resolved'])
            self.assertEqual(unshrunk['gamma'], max(0., data[0]) / data[2] if original['resolved'] else 0.)

    def test_native_cpu_prefix_and_four_suffixes_restore_scope_and_write_artifacts(self):
        import torch
        from modules.diffusion_model import BaseDiffusionModel, _precompute_diffusion_params

        class TinyNetwork(torch.nn.Module):
            def forward(self, x, timestep):
                return .01 * x + timestep.reshape(-1, 1, 1, 1) * 1e-5

        class TinyDiffusion:
            device, num_steps = 'cpu', 1000
            model = TinyNetwork()
            alphas_cumprod = _precompute_diffusion_params()['alphas_cumprod']
            _predict_eps = BaseDiffusionModel._predict_eps

        model = TinyDiffusion()
        task = 'gaussian_deblur'
        grid = rt.panel.schedule('zaps')[0]
        case = dict(task=task, image_id='00020', seed=1020, key='gaussian_deblur_00020_n050_s1020', sigma=.05)
        truth = torch.linspace(-1., 1., 3 * 16 * 16).reshape(1, 3, 16, 16)
        y = rt.a154.parent.operator('zaps', case, 'cpu', None).H(truth) + .05
        original_setup = rt.runtime.rules.configuration
        original_prefix = rt.runtime.train_prefix
        original_suffix = rt.runtime._custom_suffix
        state = {}

        def capture(*args):
            state['prefix'] = original_prefix(*args)
            return state['prefix']

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(rt.runtime.rules, 'configuration', lambda task: original_setup(task, size=16)), \
                patch.object(rt.runtime, 'train_prefix', capture), patch.object(rt.a154, 'scored', measured):
            root = Path(temporary)
            run = a156.Run(root, root / 'parent', None)
            run.config['environment'] = dict(device={'name': 'test CPU'})
            run.gate['tasks'][task]['cases']['00020']['observation_source'] = 'regenerated_by_A154_protocol'
            record = run.run_case('formal', {'grid': grid}, case, truth, y, None, model, rt.ARMS)
            self.assertEqual(record['actual_model_cost'], dict(forwards=390, optimizer_backward_completed=13))
            self.assertEqual(len({arm['final_rng']['cpu'] for arm in record['arms'].values()}), 1)
            self.assertIs(rt.runtime.scalar_rule.select, rt.ORIGINAL_SELECT)
            self.assertIs(rt.runtime.repaired.exact_diagonal_with_native_straight_through, rt.ORIGINAL_DIAGONAL)
            self.assertIs(rt.runtime._custom_suffix, original_suffix)
            traces = {}
            for arm in rt.ARMS:
                folder = root / 'cases' / task / case['key']
                trace = files.read(folder / f'{arm}_trace.json')['trace']
                traces[arm] = trace
                self.assertEqual([step['t'] for step in trace], grid)
                for step in trace:
                    self.assertEqual(step['counts']['forwards'], 1)
                    expected = rt.select_target(arm.split('_')[0], step['residual_response_dot'],
                                                step['residual_energy'], step['response_energy'],
                                                step['measurements'], step['sigma'])
                    self.assertEqual(step['scalar'], expected)
                    if arm.endswith('K1'):
                        self.assertLessEqual(step['proxy_final'], step['proxy_initial'] + 2e-5)
                    else:
                        self.assertEqual(step['counts']['Ht'], 1)
                if arm.startswith('original'):
                    op = rt.a154.parent.operator('zaps', case, 'cpu', None)
                    legacy, detail = rt.runtime.run_suffix(model, op, y, case,
                        rt.a154.parent.ZAPS_SUFFIXES['SCALAR' if arm.endswith('SCALAR') else 'DIAGONAL'], state['prefix'])
                    self.assertEqual(rt.tensor_id(legacy), record['arms'][arm]['output'])
                    self.assertEqual([row['scalar'] for row in trace], [row['scalar'] for row in detail['trace']])
            for mode in ('original', 'one'):
                scalar, k1 = (traces[f'{mode}_{control}'][0] for control in ('SCALAR', 'K1'))
                for field in ('gamma', 'omega', 'target_energy', 'response_energy'):
                    self.assertEqual(scalar[field], k1[field])
            for mode in ('original', 'one'):
                self.assertGreater(record['arms'][f'{mode}_K1']['physical_updates'], 0)
            run.rows.append(a156.pair_row(task, '00020', record))
            run.status.update(status='failed', error='CPU fixture exercises partial result persistence')
            run.set_branch('same_batch_four_arms')
            run.finish()
            for file in ('status.json', 'resolved_config.json', 'summary.json', 'gate.json', 'manifest.json',
                         'cost_ledger.json', 'paired_per_image.csv', 'SUMMARY.txt'):
                self.assertTrue((root / file).is_file(), file)
            self.assertIn('D_one_psnr', (root / 'paired_per_image.csv').read_text())
            self.assertEqual(files.read(root / 'status.json')['actual_cost']['forwards'], 390)
            reuse = a156.Run(root / 'reuse', root / 'parent', None)
            reuse.config['environment'] = run.config['environment']
            reuse.gate['tasks'][task]['cases']['00020']['observation_source'] = 'verified_A154_archive'
            history = {arm: dict(record['arms'][f'original_{arm}'], source='A154_history',
                                 record={'path': 'parent/run.json', 'sha256': 'fixture'}) for arm in ev.ORIGINAL_ARMS}
            reused = reuse.run_case('formal', {'grid': grid}, case, truth, y, None, model, rt.ARMS[2:], history)
            self.assertEqual(reused['actual_model_cost'], dict(forwards=330, optimizer_backward_completed=11))
            self.assertEqual(set(reused['arms']['original_K1']), {'source', 'historical_arm', 'record', 'trace'})
            self.assertEqual(a156.pair_row(task, '00020', reused, history)['original_K1_psnr'],
                             record['arms']['original_K1']['quality']['psnr'])

    def test_global_history_fallback_stop_and_replay_tolerances(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = a156.Run(root, root / 'parent', None)
            gate = run.gate
            self.assertEqual(a156.choose_branch(gate), 'stop')
            for task in gate['tasks'].values():
                task.update(frozen_inputs_passed=True, environment_passed=True)
                for row in task['cases'].values():
                    row['eligible'] = True
                task['replay']['passed'] = True
            self.assertEqual(sum(len(task['cases']) for task in gate['tasks'].values()), 20)
            self.assertEqual(a156.choose_branch(gate), 'historical_reuse')
            last = gate['tasks'][ev.TASKS[-1]]
            last['cases']['00029']['eligible'] = False
            self.assertEqual(a156.choose_branch(gate), 'same_batch_four_arms')
            last['cases']['00029']['eligible'] = True
            last['environment_passed'] = False
            self.assertEqual(a156.choose_branch(gate), 'same_batch_four_arms')
            last['environment_passed'] = True
            last['replay']['passed'] = False
            self.assertEqual(a156.choose_branch(gate), 'same_batch_four_arms')
            last['frozen_inputs_passed'] = False
            self.assertEqual(a156.choose_branch(gate), 'stop')
            old = dict(quality=dict(psnr=1., ssim=.7, lpips=.3), raw_mse=.01, record={'sha256': 'fixture'})
            for metric, limit in ev.LIMITS.items():
                for scale, passed in ((.99, True), (1.01, False)):
                    new = dict(old, quality=dict(old['quality']))
                    container = new if metric == 'raw_mse' else new['quality']
                    container[metric] += scale * limit
                    self.assertEqual(ev.compare_metrics(new, old)['passed'], passed, metric)

    def test_native_a154_manifest_allows_same_batch_only_with_frozen_inputs(self):
        import numpy as np
        from PIL import Image

        writer = rt.a154
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent, images, a102 = (root / name for name in ('A154', 'images', 'A102'))
            images.mkdir()
            a102.mkdir()
            for image_id in ev.IDS:
                Image.new('RGB', (256, 256), (int(image_id), 2, 3)).save(images / f'{image_id}.png')
            weight = root / 'ffhq.pt'
            weight.write_bytes(b'fixture checkpoint identity')
            checkpoint = dict(path=str(weight), sha256=files.digest(weight))
            kernel = a102 / 'motion_kernel.npy'
            np.save(kernel, np.eye(61, dtype=np.float32), allow_pickle=False)
            files.write(a102 / 'plan.json', dict(experiment=rt.runtime.rules.EXPERIMENT,
                        checkpoint=checkpoint, cases=[], motion_kernel_sha256=files.digest(kernel)))

            # Stop the real producer immediately after it writes its plan.
            with patch.object(rt.runtime.rules, 'ROOT', str(a102)), \
                    patch.object(writer.parent, 'ROOT', root / 'A149'), \
                    patch.object(writer.transfer, 'ROOT', root / 'A153'), \
                    patch.object(writer.panel.admission, 'check', side_effect=RuntimeError('fixture before model')):
                for task in ev.TASKS:
                    tag = f'zaps_{task}'
                    grid = rt.panel.schedule('zaps')[0]
                    files.write(root / 'A149' / tag / 'resolved_config.json', dict(experiment='A149', host='zaps',
                                task=task, cases=[dict(image_id=id_, image_sha256='development') for id_ in writer.parent.IDS],
                                checkpoint=checkpoint, grid=grid, positions=grid,
                                kernel=str(kernel) if task == 'motion_deblur' else None))
                    files.write(root / 'A153' / tag / 'summary.json', dict(experiment='A153', host='zaps', task=task,
                                status='complete', group=dict(images=len(writer.parent.IDS), lowest_passing_depth='K1')))
                    with self.assertRaisesRegex(RuntimeError, 'fixture before model'):
                        writer.execute('zaps', task, 'holdout', parent / f'holdout_{tag}', None, images)

            def preflight(name):
                run = a156.Run(root / name, parent, None)
                run.preflight_files()
                return run, a156.choose_branch(run.gate)

            original = {}
            for task in ev.TASKS:
                path = parent / f'holdout_zaps_{task}' / 'resolved_config.json'
                report = files.read(path)
                self.assertEqual({Path(recorded).name for recorded in report['code_sha256']}, {
                    ev.PARENT_SCRIPT, 'diag_a153_depth_transfer.py', 'diag_a150_guarded_temporal_confirmation.py',
                    'A154_depth_holdout_sr_audit.md'})
                original[task] = path, report

            run, branch = preflight('intact')
            self.assertEqual(branch, 'same_batch_four_arms')
            for state in run.gate['tasks'].values():
                self.assertTrue(state['frozen_inputs_passed'])
                self.assertEqual(tuple(state['cases']), ev.IDS)
                for row in state['cases'].values():
                    self.assertIn('run.json', row['errors'][0])

            task = ev.TASKS[-1]
            path, report = original[task]
            initial = copy.deepcopy(report)
            entry = next(key for key in initial['code_sha256'] if Path(key).name == ev.PARENT_SCRIPT)
            initial['code_sha256'][entry] = ev.PARENT_SCRIPT_SHA[ev.INITIAL_PARENT]
            files.write(path, initial)
            run, branch = preflight('initial-producer')
            self.assertEqual(branch, 'same_batch_four_arms')
            self.assertEqual(run.manifest['tasks'][task]['compatible_parent_commits'], [ev.INITIAL_PARENT])

            for filename in (ev.PARENT_SCRIPT, *ev.PARENT_DEPENDENCIES):
                mutated = copy.deepcopy(report)
                key = next(key for key in mutated['code_sha256'] if Path(key).name == filename)
                mutated['code_sha256'][key] = '0' * 64
                files.write(path, mutated)
                with self.subTest(filename=filename):
                    self.assertEqual(preflight(f'mismatch-{filename}')[1], 'stop')

            mutated = copy.deepcopy(report)
            key = next(key for key in mutated['code_sha256'] if Path(key).name == ev.PARENT_DEPENDENCIES[1])
            mutated['code_sha256'].pop(key)
            files.write(path, mutated)
            run, branch = preflight('missing-active-dependency')
            self.assertEqual(branch, 'stop')
            self.assertIn(ev.PARENT_DEPENDENCIES[1], run.gate['tasks'][task]['errors'][0])

            mutated = copy.deepcopy(report)
            mutated['settings']['grid'][0] -= 1
            files.write(path, mutated)
            self.assertEqual(preflight('changed-grid')[1], 'stop')

            files.write(path, report)
            np.save(kernel, np.zeros((61, 61), dtype=np.float32), allow_pickle=False)
            run, branch = preflight('changed-kernel')
            self.assertEqual(branch, 'stop')
            self.assertIn('Frozen input SHA-256 mismatch', run.gate['tasks'][task]['errors'][0])

    def test_motion_uses_the_flipped_kernel_adjoint(self):
        import numpy as np
        import torch

        kernel = np.zeros((61, 61), dtype=np.float32)
        kernel[30, 30], kernel[31, 28] = .25, .75
        counts = dict.fromkeys(rt.COST, 0)
        op = rt.make_operator({'task': 'motion_deblur'}, 'cpu', kernel, counts)
        generator = torch.Generator().manual_seed(156)
        x, u = [torch.randn((1, 3, 12, 12), generator=generator) for _ in range(2)]
        hx, htu = op.H(x), op.transpose(u)
        torch.testing.assert_close((hx.double() * u).sum(), (x.double() * htu).sum(), rtol=1e-6, atol=1e-6)
        self.assertEqual((counts['H'], counts['Ht']), (1, 1))

    def test_archive_requires_full_case_and_hash_and_preserves_frozen_observation(self):
        import torch

        task = ev.TASKS[0]
        case = dict(task=task, image_id='00020')
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            obs_path = folder / 'observation.pt'
            torch.save(dict(y=torch.zeros(1, 3, 256, 256), mask=None), obs_path)
            artifacts = {'observation.pt': files.digest(obs_path)}
            arms = {}
            for arm in ('SCALAR', 'K1', 'K4', 'K12'):
                arms[arm] = dict(quality=dict(psnr=20., ssim=.8, lpips=.08), raw_mse=.03, full_seconds=1.,
                                 timing_status='no_other_pid_sampled', method_nfe=300, input_vjp=0,
                                 physical_updates=30 if arm == 'K1' else 0)
                trace = folder / f'{arm}_trace.json'
                files.write(trace, dict(physical=[dict(updates=1)] * arms[arm]['physical_updates'], temporal=[]))
                artifacts[trace.name] = files.digest(trace)
            cost = dict(forwards=390, forward_attempts=390, optimizer_backward_attempts=13,
                        input_vjp_attempts=0, input_jvp_attempts=0)
            row = dict(case=case, arms=arms, cost=cost, artifacts=artifacts, status='complete')
            files.write(folder / 'run.json', row)
            gate = {'errors': []}
            qualified = ev.inspect_case(folder, {'arms': list(arms)}, case, row, gate)
            self.assertEqual(set(qualified['arms']), {'SCALAR', 'K1'})
            self.assertEqual(gate['errors'], [])
            self.assertEqual(ev.load_observation(qualified['observation']).shape, (1, 3, 256, 256))
            gate = {'errors': []}
            qualified = ev.inspect_case(folder, {'arms': list(arms)}, case, None, gate)
            self.assertEqual(set(qualified), {'observation'})
            self.assertIn('summary case', gate['errors'][0])
            obs_path.write_bytes(b'changed')
            gate = {'errors': []}
            qualified = ev.inspect_case(folder, {'arms': list(arms)}, case, row, gate)
            self.assertEqual(set(qualified), {'arms'})
            self.assertIn('SHA-256', gate['errors'][0])


if __name__ == '__main__':
    unittest.main()
