"""CPU tests for the A159 cohort, real shared suffixes and reporting gates."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from utils import diag_a159_imagenet_2x2 as a159
from utils import a159_imagenet_evidence as frozen
from utils.test_a156_frozen_strong_scalar_2x2 import measured

rt, files = a159.rt, a159.files


class A159Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from torch._dynamo import trace_rules

        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        trace_rules.get_torch_obj_rule_map()

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.previous_threads)

    def test_exact_ten_image_selection_and_path_relocation(self):
        from PIL import Image

        self.assertEqual(tuple(frozen.IMAGE_HASHES), tuple(f'{index:05d}' for index in range(10)))
        self.assertEqual(len(set(frozen.IMAGE_HASHES.values())), 10)
        self.assertEqual(frozen.PANEL_SOURCE['archive_commit'], '3ddd77f04d01622b58ef409702f9abd7ba50bfcf')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            hashes = {}
            for index, image_id in enumerate(frozen.IMAGE_HASHES):
                path = root / f'{image_id}.png'
                Image.new('RGB', (256, 256), (index, 0, 0)).save(path)
                hashes[image_id] = files.digest(path)
            (root / '00010.png').write_text('extra file never selected')
            with self.assertRaisesRegex(ValueError, 'SHA-256 differs'):
                frozen.frozen_images(root)
            with patch.object(frozen, 'IMAGE_HASHES', hashes):
                images = frozen.frozen_images(root)
                gaussian, motion = (frozen.cases(images, task) for task in a159.TASKS)
                self.assertEqual(list(images), list(hashes))
                self.assertEqual(len(gaussian), 10)
                for left, right in zip(gaussian, motion):
                    self.assertEqual(left['dataset'], 'imagenet')
                    self.assertTrue(Path(left['image']).is_relative_to(root))
                    for key in ('image_id', 'image_sha256', 'measurement_seed', 'seed', 'sigma'):
                        self.assertEqual(left[key], right[key])
                    self.assertEqual(left['sigma'], .05)
                    self.assertNotEqual(left['key'], right['key'])
                (root / '00009.png').unlink()
                with self.assertRaises(FileNotFoundError):
                    frozen.frozen_images(root)

    def test_fresh_observation_is_reproducible_and_does_not_consume_global_rng(self):
        import torch

        clean = torch.zeros(1, 3, 256, 256)
        entry = torch.get_rng_state()
        y, normal, evidence = frozen.observation(clean, 1000)
        other_y, other_normal, other = frozen.observation(clean + .2, 1000)
        self.assertTrue(torch.equal(torch.get_rng_state(), entry))
        self.assertTrue(torch.equal(y, .05 * normal))
        self.assertTrue(torch.equal(normal, other_normal))
        self.assertEqual(evidence['standard_noise_tensor'], other['standard_noise_tensor'])
        self.assertFalse(torch.equal(y, other_y))
        self.assertNotEqual(evidence['observation_tensor'], other['observation_tensor'])
        self.assertLess(abs(evidence['measured_noise_rms'] - .05), .001)

    def test_check_accepts_environment_and_cli_paths_without_a_run(self):
        import os

        def qualify(data, checkpoint, motion, config, manifest):
            self.assertEqual((data, checkpoint, motion), (Path('/tmp/a159-data').resolve(),
                             Path('/tmp/override.pt').resolve(), Path('/tmp/a159-kernel.npy').resolve()))
            config.update(commit='locked')
            manifest.update(images={}, checkpoint={}, motion_kernel={})

        def qualify_software(config, manifest):
            config['software'] = dict(packages={'torch': 'fixture'})
            manifest['software_sources'] = dict(lpips_weights=dict(alexnet_backbone={'sha256': 'fixture'}))

        output = io.StringIO()
        with patch.dict(os.environ, {'A159_DATA': '/tmp/a159-data', 'A159_GPU': '2',
                                     'A159_CHECKPOINT': '/tmp/a159-model.pt',
                                     'A159_MOTION_KERNEL': '/tmp/a159-kernel.npy'}), \
                patch('sys.argv', ['a159', '--check', '--checkpoint', '/tmp/override.pt']), \
                patch.object(a159, 'qualify', qualify), patch.object(a159, 'qualify_software', qualify_software), \
                patch.object(a159.Run, 'execute', side_effect=AssertionError('CPU check must not start a run')), \
                redirect_stdout(output):
            a159.main()
        self.assertIn('"status": "passed"', output.getvalue())
        self.assertIn('"alexnet_backbone"', output.getvalue())

    def test_nine_gib_resource_check_records_shortages_and_stops_before_model_load(self):
        import torch
        from modules import diffusion_model

        admission = rt.panel.admission
        gib = admission.GIB
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(a159.os.environ, {'CUDA_VISIBLE_DEVICES': '2'}), \
                patch.object(a159, 'qualify', return_value={}), patch.object(a159, 'qualify_software'), \
                patch.object(torch.cuda, 'is_available', return_value=True), \
                patch.object(torch.cuda, 'device_count', return_value=1), \
                patch.object(admission.shutil, 'disk_usage', return_value=SimpleNamespace(free=2 * gib)), \
                patch.object(diffusion_model, 'ImageNetDiffusionModel') as load_model:
            for free_gib in (5, 8):
                with self.subTest(free_gib=free_gib):
                    root = Path(temporary) / f'gpu-free-{free_gib}'
                    output = io.StringIO()
                    with patch('sys.argv', ['a159', '--root', str(root), '--gpu', '2']), \
                            patch.object(torch.cuda, 'mem_get_info', return_value=(free_gib * gib, 16 * gib)), \
                            redirect_stdout(output):
                        with self.assertRaisesRegex(admission.ResourceShortage, 'required 9 GiB'):
                            a159.main()
                    self.assertIn(f'A159 RESOURCES: GPU free={free_gib}.00 GiB (need 9)', output.getvalue())
                    config = files.read(root / 'resolved_config.json')
                    self.assertEqual(config['resources']['required_gpu_free_bytes'], 9 * gib)
                    self.assertFalse(config['resources']['passed'])
                    status = files.read(root / 'status.json')
                    self.assertEqual((status['stage'], status['status'], status['branch']),
                                     ('preflight_resources', 'failed', 'stop'))
                    self.assertIn('required 9 GiB', (root / 'SUMMARY.txt').read_text())
                    self.assertEqual(status['actual_cost']['forwards'], 0)
            load_model.assert_not_called()

    def test_resource_boundary_and_legacy_default(self):
        admission = rt.panel.admission
        fake_cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                    mem_get_info=lambda: (9 * admission.GIB, 16 * admission.GIB))
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, redirect_stdout(output), \
                patch.object(admission.shutil, 'disk_usage', return_value=SimpleNamespace(free=admission.GIB)):
            torch = SimpleNamespace(cuda=fake_cuda)
            a159_limits = admission.check(torch, root, minimum_gpu_free=9 * admission.GIB, experiment='A159')
            legacy_limits = admission.check(torch, root)
        self.assertTrue(a159_limits['passed'])
        self.assertEqual(a159_limits['required_gpu_free_bytes'], 9 * admission.GIB)
        self.assertEqual(legacy_limits['required_gpu_free_bytes'], 6 * admission.GIB)
        self.assertIn('A159 RESOURCES: GPU free=9.00 GiB (need 9)', output.getvalue())
        self.assertIn('A126 RESOURCES: GPU free=9.00 GiB (need 6)', output.getvalue())

    def test_qualification_maps_real_imagenet_manifest_to_a156_execution_grid(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint, motion = root / 'imagenet.pt', root / 'motion.npy'
            np.save(motion, np.zeros((61, 61), dtype=np.float32))
            images = {image_id: dict(path=str(root / f'{image_id}.png'), sha256=digest)
                      for image_id, digest in frozen.IMAGE_HASHES.items()}
            real_checked_ref = frozen.checked_ref

            def checked_ref(path, expected):
                if path == checkpoint:
                    self.assertEqual(expected, frozen.protocol.CHECKPOINTS['imagenet']['sha256'])
                    return dict(path=str(path), sha256=expected)
                return real_checked_ref(path, expected)

            def git(command, *_args):
                return '' if command == 'status' else 'fixture'

            config, manifest = dict(tasks={}), {}
            with patch.object(a159.ev, 'git', git), \
                    patch.object(a159.subprocess, 'run', return_value=SimpleNamespace(returncode=0)), \
                    patch.object(frozen, 'frozen_images', return_value=images), \
                    patch.object(frozen, 'checked_ref', checked_ref), \
                    patch.object(frozen, 'MOTION_SHA', files.digest(motion)):
                kernels = a159.qualify(root, checkpoint, motion, config, manifest)
            self.assertEqual(config['grid'], rt.panel.schedule('zaps')[0])
            self.assertEqual(config['grid'][0], 999)
            self.assertEqual(config['grid'][-1], 0)
            self.assertEqual([config['tasks'][task]['sampler']['lr'] for task in a159.TASKS], [.01, .01])
            self.assertEqual([len(config['tasks'][task]['cases']) for task in a159.TASKS], [10, 10])
            self.assertIsNone(kernels['gaussian_deblur'])
            self.assertEqual(kernels['motion_deblur'].shape, (61, 61))

    def test_formal_uses_all_cases_and_checks_batch_cost(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = a159.Run(root, None)
            kernels, prepared = {}, {}
            images = {image_id: dict(path=f'{image_id}.png', sha256=digest)
                      for image_id, digest in frozen.IMAGE_HASHES.items()}
            for task in a159.TASKS:
                kernels[task] = object()
                cfg = run.config['tasks'][task] = dict(cases=frozen.cases(images, task))
                for case in cfg['cases']:
                    key = case['key']
                    run.gate['tasks'][task]['cases'][case['image_id']] = dict(evidence=key)
                    prepared[key] = (object(), object())
            calls = []

            def run_case(stage, cfg, case, truth, y, kernel, model, arms, **kwargs):
                index = len(calls)
                offset = (index // 10 + index % 10) % 4
                task, image_id, key = case['task'], case['image_id'], case['key']
                self.assertEqual(arms, rt.ARMS[offset:] + rt.ARMS[:offset])
                self.assertEqual((truth, y, kernel, kwargs['observation_evidence']), (*prepared[key], kernels[task], key))
                self.assertIs(kwargs['audit_trace'], frozen.audit_steps)
                calls.append((task, image_id))
                run.manifest['case_runs'][f'formal/{task}/{image_id}'] = {'path': key}
                counts = dict(**a159.CASE_COST, forward_attempts=390, optimizer_backward_attempts=13)
                if index == 19:
                    counts['forwards'] -= 1
                run.ledger['formal'][key] = dict(counts=counts)
                audits = {arm: dict(status='passed', steps_checked=30) for arm in rt.ARMS}
                return dict(actual_model_cost=a159.CASE_COST, suffix_audits=audits)

            with patch.object(run, 'run_case', run_case), \
                    patch.object(a159, 'pair_row', lambda case, _: dict(task=case['task'], image_id=case['image_id'])), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'batch budget differs'):
                    run.formal(None, kernels, prepared)
            self.assertEqual(calls, [(task, image_id) for task in a159.TASKS for image_id in frozen.IMAGE_HASHES])
            self.assertEqual(run.status['paired_images'], dict.fromkeys(a159.TASKS, 10))
            self.assertEqual(run.status['actual_cost']['forwards'], 7799)

    def test_two_tasks_real_four_arm_pairing_and_failed_audit(self):
        import numpy as np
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

        kernel = np.zeros((61, 61), dtype=np.float32)
        kernel[30, 29:33] = [.1, .2, .3, .4]
        # At level 3 the smallest input band must still fit all eight db4 taps.
        truth = torch.linspace(-1., 1., 3 * 32 * 32).reshape(1, 3, 32, 32)
        original_setup = rt.runtime.rules.configuration
        grid = rt.panel.schedule('zaps')[0]
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(rt.runtime.rules, 'configuration', lambda task: original_setup(task, size=32)), \
                patch.object(rt.a154, 'scored', measured):
            root = Path(temporary)
            run = a159.Run(root, None)
            run.config['environment'] = dict(device={'name': 'test CPU'})
            for task, blur in zip(a159.TASKS, (None, kernel)):
                image_id = '00000'
                case, = frozen.cases({image_id: dict(path='00000.png', sha256=frozen.IMAGE_HASHES[image_id])}, task)
                op = rt.a154.parent.operator('zaps', case, 'cpu', blur)
                clean = op.H(truth)
                y = clean + .05
                evidence = dict(observation_tensor=rt.tensor_id(y), standard_noise_tensor=rt.tensor_id(torch.ones_like(y)),
                                measured_noise_rms=.05)
                run.gate['tasks'][task]['cases'][image_id] = dict(observation_source=a159.OBSERVATION_SOURCE)
                state = run.run_case('formal', {'grid': grid}, case, truth, y, blur, TinyDiffusion(), rt.ARMS,
                                     observation_evidence=evidence, audit_trace=frozen.audit_steps)
                folder = root / 'cases' / task / case['key']
                self.assertEqual(state['actual_model_cost'], a159.CASE_COST)
                self.assertEqual(state['observation_tensor'], evidence['observation_tensor'])
                self.assertEqual(set(state['arms']), set(rt.ARMS))
                physical = ('H', 'Ht', 'dwt_analysis', 'dwt_synthesis')
                prefix_counts = state['phases']['prefix']['counts']
                self.assertEqual(tuple(prefix_counts[key] for key in physical), (279, 270, 270, 270))
                k1_counts = {'ZERO_PROXY_GRADIENT': (4, 2, 3, 2),
                             'ZERO_PROXY_CURVATURE': (5, 2, 3, 3),
                             'CLOSED_DIAGONAL_ACCEPTED': (6, 2, 3, 4)}
                for arm in rt.ARMS:
                    detail = files.read(folder / f'{arm}_trace.json')
                    self.assertEqual(detail['entry']['noise'], state['prefix']['initial'])
                    self.assertEqual(detail['entry']['rng'], state['prefix']['entry_rng'])
                    self.assertEqual(detail['final_rng'], state['paired_rng'])
                    self.assertEqual([row['t'] for row in detail['trace']], grid)
                    self.assertEqual(state['suffix_audits'][arm]['status'], 'passed')
                    self.assertEqual(state['suffix_audits'][arm]['steps_checked'], 30)
                    for step in detail['trace']:
                        expected = (3, 1, 1, 1) if arm.endswith('SCALAR') else k1_counts[step['status']]
                        self.assertEqual(tuple(step['counts'][key] for key in physical), expected)
                    phase_counts = state['phases'][arm]['counts']
                    self.assertEqual(tuple(phase_counts[key] - sum(step['counts'][key] for step in detail['trace'])
                                           for key in physical), (1, 0, 0, 0))
                run.rows.append(a159.pair_row(case, state))

            detail = files.read(folder / 'one_K1_trace.json')
            detail['trace'][3]['omega'] = .8
            with self.assertRaisesRegex(ValueError, 'step target'):
                frozen.audit_steps('one_K1', detail, state)
            self.assertEqual(state['suffix_audits']['one_K1']['steps_checked'], 3)
            detail = files.read(folder / 'one_K1_trace.json')
            detail['trace'][4]['proxy_initial'] += 10.
            with self.assertRaisesRegex(ValueError, 'nested K1'):
                frozen.audit_steps('one_K1', detail, state)
            bad_image = '00001'
            bad_case = dict(case, image_id=bad_image, key='bad_observation')
            run.gate['tasks'][task]['cases'][bad_image] = dict(observation_source=a159.OBSERVATION_SOURCE)
            with self.assertRaisesRegex(ValueError, 'observation differs'):
                run.run_case('formal', {'grid': grid}, bad_case, truth, y + .01, blur, TinyDiffusion(), rt.ARMS,
                             observation_evidence=evidence, audit_trace=frozen.audit_steps)
            run.status.update(status='failed', error='fixture failure')
            run.finish()
            report = files.read(root / 'summary.json')
            self.assertEqual(report['interpretation']['outcome'], 'gate_failed')
            self.assertEqual(report['actual_cost']['forwards'], 780)
            self.assertEqual(report['actual_cost']['input_vjp_attempts'], 0)
            self.assertNotIn('interaction', report['groups'][task]['effects'])
            self.assertIn('fixture failure', (root / 'SUMMARY.txt').read_text())

    def test_complete_summary_reports_both_factors_interaction_and_clock_denominators(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = a159.Run(root, None)
            for task in a159.TASKS:
                for i, image_id in enumerate(frozen.IMAGE_HASHES):
                    gate = run.gate['tasks'][task]
                    gate['formal'][image_id] = dict(status='passed')
                    gate['geometry'] = dict(passed=True)
                    case = dict(task=task, image_id=image_id, dataset='imagenet', sigma=.05,
                                image_sha256=frozen.IMAGE_HASHES[image_id], measurement_seed=1000+i, seed=1000+i)
                    state = dict(observation_source=a159.OBSERVATION_SOURCE, arms={}, suffix_audits={},
                                 observation_evidence=dict(observation_tensor={'sha256': 'y'},
                                                           standard_noise_tensor={'sha256': 'n'},
                                                           measured_noise_rms=.05))
                    for j, arm in enumerate(rt.ARMS):
                        gain = [0., .1, .2, .5][j]
                        state['arms'][arm] = dict(quality=dict(psnr=20.+gain, ssim=.5+gain, lpips=.8-gain),
                                                  raw_mse=.8-gain, full_seconds=2.**j, source='test',
                                                  timing_status='no_other_pid_sampled' if i < 6 else 'shared',
                                                  physical_updates=0)
                        state['suffix_audits'][arm] = dict(physical_residual_mse=.04)
                    run.rows.append(a159.pair_row(case, state))
            run.status.update(status='complete', stage='complete', branch='same_batch_four_arms')
            run.finish()
            report = files.read(root / 'summary.json')
            self.assertEqual(report['interpretation'],
                             dict(outcome='positive_support', psnr_support_with_nonworsening_ssim_lpips=True))
            for task in a159.TASKS:
                stats = report['groups'][task]
                self.assertEqual(set(stats['effects']), set(a159.EFFECTS))
                self.assertAlmostEqual(stats['effects']['interaction']['psnr']['mean'], .2)
                self.assertEqual(stats['effects']['D_one']['lpips']['strict_wins'], 10)
                self.assertEqual(stats['clock']['one/original_K1'],
                                 dict(pairs=10, median=4., both_no_other_pid_sampled=6, unshared_median=4.))
            self.assertEqual(len((root / 'paired_per_image.csv').read_text().splitlines()), 21)
            summary = (root / 'SUMMARY.txt').read_text()
            for key in ('gaussian_deblur', 'motion_deblur', 'K1_one_minus_original', 'interaction',
                        'wins=10/10', 'worst=00000', 'no-other-PID pairs=6/10', 'NFE=300',
                        'Mean SSIM and mean LPIPS do not worsen on either task.'):
                self.assertIn(key, summary)
            run.status.update(status='failed', error='batch budget failed')
            run.finish()
            self.assertEqual(files.read(root / 'summary.json')['interpretation']['outcome'], 'gate_failed')
            self.assertNotIn('positive_support', (root / 'SUMMARY.txt').read_text())

    def test_ssim_and_lpips_ties_are_nonworsening_and_psnr_stays_primary(self):
        groups = {task: dict(effects=dict(D_one=dict(psnr=dict(mean=.1, strict_wins=6),
                                                     ssim=dict(mean=0.), lpips=dict(mean=0.)))) for task in a159.TASKS}
        self.assertEqual(a159.interpretation(groups),
                         dict(outcome='positive_support', psnr_support_with_nonworsening_ssim_lpips=True))
        one_task = groups[a159.TASKS[0]]['effects']['D_one']
        for metric, delta in (('ssim', -1e-8), ('lpips', 1e-8)):
            with self.subTest(metric=metric):
                one_task[metric]['mean'] = delta
                self.assertEqual(a159.interpretation(groups),
                                 dict(outcome='positive_support', psnr_support_with_nonworsening_ssim_lpips=False))
                one_task[metric]['mean'] = 0.
        one_task['psnr']['strict_wins'] = 5
        self.assertEqual(a159.interpretation(groups),
                         dict(outcome='uncertain', psnr_support_with_nonworsening_ssim_lpips=False))
