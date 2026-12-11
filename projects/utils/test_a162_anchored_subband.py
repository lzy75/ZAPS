"""CPU tests for the numerical update and the paired A162 production path."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from modules.wavelet import OrthogonalDWT2D
from utils import a161_imagenet as p0
from utils import a162_anchored_subband as method
from utils import diag_a161_paper_table_completion as runner
from utils import diag_a162_anchored_subband as driver
from utils.diag_a162_operator_gram import kernel_array
from utils.test_a161_scalar_anchor import Network, harness


def controls():
    return dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0)


class SubbandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bvls_null_weak_collinearity_and_bounds(self):
        columns = np.array([[1., 1., 0., 0.], [0., 0., 1e-8, 0.]])
        displacement, status = method.bounded_fit(columns.T @ columns, columns.T @ [10., 1.], .5)
        self.assertEqual(status, 'QUALIFIED')
        np.testing.assert_allclose(displacement[:2], [.25, .25], atol=1e-13)
        self.assertLess(abs(displacement[2]), 1e-6)
        self.assertEqual(displacement[3], 0.)
        down, _ = method.bounded_fit(np.eye(4), np.full(4, -10.), .5)
        np.testing.assert_allclose(down, -.5)
        np.testing.assert_array_equal(method.bounded_fit(np.zeros((4, 4)), np.zeros(4), .5)[0], 0.)
        np.testing.assert_array_equal(method.bounded_fit(np.eye(4), np.ones(4), 0.)[0], 0.)
        self.assertEqual(method.bounded_fit(np.full((4, 4), np.inf), np.ones(4), .5)[1], 'NONFINITE_GRAM')

    def test_projectors_cover_disjoint_mallat_scales_and_preserve_shape(self):
        wave = OrthogonalDWT2D()
        q = torch.randn(1, 3, 256, 128, generator=torch.Generator().manual_seed(162))
        groups = method.scale_groups(q.shape)
        coefficients = wave.analysis(q)
        regions = [method.select_band(torch.ones_like(q), slices) for _, slices in groups]
        self.assertTrue(torch.equal(sum(regions), torch.ones_like(q)))
        parts = [wave.synthesis(coefficients * mask) for mask in regions]
        self.assertTrue(all(p.shape == q.shape and p.dtype == q.dtype for p in parts))
        self.assertLess(p0.rel_error(sum(parts), q), method.RTOL)
        for i, first in enumerate(parts):
            for second in parts[i+1:]:
                corr = float((first.double()*second.double()).sum() /
                             (first.double().norm()*second.double().norm()))
                self.assertLess(abs(corr), 1e-6)

    def test_masked_actual_objective_and_scalar_surrogate_gradient(self):
        wave = OrthogonalDWT2D()
        q = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(76), requires_grad=True)
        clean = torch.full_like(q, .01)
        mask = torch.ones((1, 1, 32, 32))
        mask[..., ::3, :] = 0.
        op = SimpleNamespace(H=lambda x: x*mask, _mask_cache=mask)
        zaps = SimpleNamespace(dwt=wave, device='cpu')
        coeff = wave.analysis(q.detach())
        parts = [wave.synthesis(method.select_band(coeff, region)) for _, region in method.scale_groups(q.shape)]
        residual = op.H(parts[0] + .3*parts[1] + .8*parts[2] + .7*parts[3])
        residual[..., ::3, :] = 98.
        with patch.object(op, 'H', wraps=op.H) as spy:
            delta, row, count = method.update(zaps, op, clean, q, residual, torch.tensor(1.), .05,
                                               controls(), clean_response=op.H(clean))
        self.assertEqual(row['status'], 'SUBBAND_ACCEPTED')
        self.assertEqual(spy.call_count, 7)
        self.assertEqual(row['scalar']['noise_energy'], 21*32*3*.05*.05)
        self.assertEqual(count['module_adjoint_actions'], 0)
        self.assertLessEqual(row['proxy_final'] + row['ridge_penalty'], row['proxy_initial'])
        delta.sum().backward()
        self.assertTrue(torch.equal(q.grad, torch.full_like(q, row['scalar']['gamma'])))
        expected = sum(gain * part for gain, part in zip(row['gains'], parts))
        self.assertLess(p0.rel_error(delta, expected), method.RTOL)

    def test_production_size_resizer_accepts_native_subband_descent_with_four_extra_h(self):
        op = p0.operator({'task': 'super_resolution'}, 'cpu')
        wave = OrthogonalDWT2D()
        q = torch.randn((1, 3, 256, 256), generator=torch.Generator().manual_seed(162))
        clean = .02 * q
        coeff = wave.analysis(q)
        shaped = wave.synthesis(sum(gain * method.select_band(coeff, group)
                                    for gain, (_, group) in zip((1., .5, .2, .8), method.scale_groups(q.shape))))
        r = op.H(shaped)
        zaps = SimpleNamespace(device='cpu', dwt=wave)
        with patch.object(op, 'H', wraps=op.H) as h, patch.object(op, 'transpose', wraps=op.transpose) as ht:
            _, pt, _ = method.update(zaps, op, clean, q, r, torch.tensor(.6), .05, controls(),
                                     clean_response=op.H(clean))
            self.assertEqual((pt['status'], h.call_count, ht.call_count), ('SUBBAND_ACCEPTED', 7, 0))

    def test_exact_scalar_fallback_on_zero_anchor_bad_reconstruction_and_actual_proxy_increase(self):
        wave = OrthogonalDWT2D()
        q = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(81), requires_grad=True)
        zaps = SimpleNamespace(device='cpu', dwt=wave)
        clean = torch.zeros_like(q)
        identity = SimpleNamespace(H=lambda x: x)
        args = (zaps, identity, clean, q)
        tail = (torch.tensor(1.), .05, controls())
        delta, row, counts = method.update(*args, -q, *tail, clean_response=clean)
        self.assertEqual((row['reason'], row['band_H'], row['gate_H']), ('ZERO_ANCHOR', 0, 0))
        self.assertTrue(torch.equal(delta, torch.zeros_like(q)))
        self.assertEqual(counts, controls())
        original = wave.synthesis
        with patch.object(wave, 'synthesis', side_effect=lambda coeff: 2*original(coeff)):
            delta, row, _ = method.update(*args, q, torch.tensor(1.), .05, controls(), clean_response=clean)
        self.assertEqual(row['reason'], 'RECONSTRUCTION_GATE')
        self.assertTrue(torch.equal(delta, q * row['scalar']['gamma']))
        values = []

        def corrupt_final(x):
            values.append(x)
            return x if len(values) != 6 else x + 10

        with patch.object(identity, 'H', side_effect=corrupt_final):
            r = q.detach() + .4*original(method.select_band(wave.analysis(q.detach()), method.scale_groups(q.shape)[0][1]))
            delta, row, _ = method.update(*args, r, torch.tensor(1.), .05, controls(), clean_response=clean)
        self.assertEqual(row['reason'], 'MEASURED_PROXY_GATE')
        self.assertTrue(torch.equal(delta, q * row['scalar']['gamma']))

    def test_native_suffixes_on_real_resizer_and_frozen_padded_blur(self):
        kernel = kernel_array()
        for dataset, task in (*driver.PRESETS[driver.PRESET], ('imagenet', 'gaussian_deblur'),
                              ('ffhq', 'super_resolution')):
            with self.subTest(dataset=dataset, task=task):
                case, config, _, model = harness(dataset, task)
                config.update(level=3, img_size=32)
                quality = dict(psnr=21., ssim=.5, lpips=.3, raw_mse=.04)
                case.update(key='fixture', image_sha256='test', historical_quality=dict(scalar=quality, K1=quality))
                truth = torch.randn((1, 3, 32, 32), generator=torch.Generator().manual_seed(44))*.3
                op = driver.runtime.make_operator(case, 'cpu', size=32, kernel=kernel)
                y = op.H(truth) + .05
                adapter = driver.SubbandCase(dict(sampler=config), case, None)
                with tempfile.TemporaryDirectory() as folder, patch.object(p0, 'metrics', return_value=quality):
                    path = Path(folder)
                    row = p0.sample_case(case, path, truth, dict(y=y, mask=None), model,
                                         dict(effective_measurements=y.numel(), y=p0.tensor_id(y), origin='fixture'), kernel=kernel,
                                         experiment=adapter)
                    self.assertTrue(all(item['matched'] for item in row['pairing']['suffix_rng_by_arm'].values()))
                    scalar, subband = (row['counts'][arm] for arm in ('scalar', 'subband'))
                    self.assertEqual(scalar['forwards'], subband['forwards'])
                    self.assertEqual(scalar['optimizer_backward_completed'], subband['optimizer_backward_completed'])
                    self.assertEqual(scalar['base_adjoint_actions'], subband['base_adjoint_actions'])
                    self.assertEqual(scalar['physical_vjp_completed'], subband['physical_vjp_completed'])
                    self.assertEqual(scalar['native_mapping_actions'], subband['native_mapping_actions'])
                    self.assertEqual(subband['input_vjp_attempts'], 0)
                    self.assertEqual(subband['input_jvp_attempts'], 0)
                    self.assertLessEqual(subband['base_H_actions']-scalar['base_H_actions'], 4 * len(case['grid']))
                    row.update(traces=adapter.traces, historical_replay={}, wall_seconds=1.)
                    if (dataset, task) in driver.PRESETS[driver.PRESET]:
                        report = driver.summary_row(row)
                        status = dict(status='incomplete', wall_seconds=2., phase='fixture')
                        driver.summarize(path, status, [report], {})
                        table = list(csv.DictReader((path/'paired_per_image.csv').read_text().splitlines()))
                        self.assertEqual(table[0]['observation_sha256'], p0.tensor_id(y)['sha256'])
                        self.assertEqual(json.loads((path/'summary.json').read_text())['completed_cases'], 1)
                    print(f'A162 native ledger {dataset}/{task}: scalar {scalar["base_H_actions"]}, '
                          f'subband {subband["base_H_actions"]}, Ht {subband["base_adjoint_actions"]}, '
                          f'native mapping {subband["native_mapping_actions"]}, physical VJP {subband["physical_vjp_completed"]}, '
                          f'acceptance {[pt["reason"] for pt in adapter.traces["subband"]]}')

    def test_gate_rejects_changed_observation_and_unknown_gpu(self):
        case, _, _, _ = harness('imagenet', 'super_resolution')
        with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '2,3'}), self.assertRaisesRegex(ValueError, 'one explicitly'):
            runner.admitted('2,3', 'imagenet')
        case.update(key='fixture', historical_y_sha256='bad')
        p = SimpleNamespace(observation=lambda *_a, **_kw: ({}, {'y': {'sha256': 'different'}}, {}))
        with patch.object(driver.p0, 'observation', p.observation), self.assertRaisesRegex(ValueError, 'SR measurement'):
            driver.imagenet_observation(case, None, op=None)

    def test_production_resource_double_admission_and_exact_identity(self):
        gpu = 'GPU-12345678-1234-1234-1234-123456789abc'
        size = 9 * 1024**3
        with patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': gpu}), \
                patch('torch.cuda.is_available', return_value=True), \
                patch('torch.cuda.device_count', return_value=1), \
                patch('torch.cuda.get_device_name', return_value='CPU fixture'), \
                patch('torch.cuda.mem_get_info', side_effect=[(size-1, 2*size), (size, 2*size)]), \
                patch('utils.diag_paper_clock_alignment.gpu_inventory', return_value=[dict(index='1', uuid=gpu)]), \
                patch('utils.diag_paper_clock_alignment.resource', return_value=dict(admitted=True)):
            with self.assertRaisesRegex(ValueError, 'GPU capacity'):
                runner.admitted(gpu, 'imagenet')
            self.assertTrue(runner.admitted(gpu, 'imagenet')['admitted'])
        args = SimpleNamespace(preset=driver.PRESET)
        with self.assertRaisesRegex(ValueError, 'ancestry'):
            driver.validate_identity(args, {'commit': 'candidate'}, lambda *_: 'other')
        identity = {'commit': 'candidate'}
        driver.validate_identity(args, identity, lambda *_: driver.PARENT)
        self.assertEqual(identity['a161_depth_parent'], driver.PARENT)

    def test_frozen_config_uses_ten_distinct_observations_and_original_grid(self):
        reference = driver.paired.protocol.read(driver.REFERENCE)
        manifest = driver.paired.protocol.read(driver.paired.MANIFEST)
        args = SimpleNamespace(preset=driver.PRESET, imagenet_dir='/fixture', motion_kernel=None, motion_parent=None)

        def fixtures(_args, source, presets):
            return [dict(dataset=dataset, task=task, sampler=p0.config(task), cases=[
                dict(image_id=image, image_sha256=sha, key=f'{dataset}_{task}_{image}_s{1000+int(image)}',
                     seed=1000+int(image), measurement_seed=1000+int(image))
                for image, sha in source[dataset]['images'].items()]) for dataset, task in presets[args.preset]]

        with patch.object(driver.paired, 'configured_cells', fixtures), \
                patch.object(driver.paired, 'file_id', side_effect=lambda path, sha: dict(path=str(path), sha256=sha)):
            sr, motion = driver.configured_cells(args, manifest, driver.PRESETS)
        self.assertEqual(tuple(c['image_id'] for c in sr['cases']), driver.IMAGES)
        self.assertEqual(len({c['historical_y_sha256'] for c in sr['cases']}), 10)
        self.assertEqual(len({c['frozen_y_archive']['sha256'] for c in motion['cases']}), 10)
        self.assertEqual(motion['cases'][-1]['measurement_seed'], 601009)
        self.assertEqual(motion['kernel'], reference['motion']['kernel'])
        self.assertEqual(motion['sampler']['level'], 3)

    def test_motion_gate_requires_a114_observation_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'y.pt'
            op = SimpleNamespace(H=lambda x:x)
            mean = torch.ones(1, 3, 256, 256)
            y = mean + .05*torch.randn(mean.shape, generator=torch.Generator().manual_seed(162))
            torch.save(dict(y=y), f)
            case = dict(task='motion_deblur', key='motion', frozen_y_archive=p0.file_id(f))
            with self.assertRaisesRegex(ValueError, 'Missing A114 motion observation archive for motion'):
                driver.imagenet_observation(dict(task='motion_deblur', key='motion'), mean, op=op)
            with patch.object(driver.p0, 'operator_gate', return_value={'status':'passed'}):
                payload, obs, _ = driver.imagenet_observation(case, mean, op=op)
            self.assertTrue(torch.equal(payload['y'], y))
            self.assertEqual(obs['archive'], case['frozen_y_archive'])
            f.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                driver.imagenet_observation(case, mean, op=op)

    def test_p0_parent_missing_metadata_or_case_has_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = {'key': 'imagenet_super_resolution_00000_s1000'}
            self.assertEqual(driver.imagenet_artifacts(root/'optional_absent_parent', case), {})
            with self.assertRaisesRegex(ValueError, 'Missing A161 P0 parent metadata.*resolved_config.json'):
                driver.imagenet_artifacts(root, case)
            runner.rules.write(root/'status.json', {'status':'complete'})
            config = dict(code=dict(commit='e87e714d248b6ecb9594c745416c5fe967f31570'))
            runner.rules.write(root/'resolved_config.json', config)
            with self.assertRaisesRegex(ValueError, 'Missing A161 P0 case list'):
                driver.imagenet_artifacts(root, case)
            runner.rules.write(root/'resolved_config.json', dict(config, cases=[{'key':'inpainting'}]))
            with self.assertRaisesRegex(ValueError, f'Expected one A161 P0 parent case {case["key"]}.*found 0'):
                driver.imagenet_artifacts(root, case)

    def test_production_first_image_routes_and_30_step_ledgers(self):
        self.check_production(driver, 'anchored-subband', 'subband')

    def check_production(self, experiment, stage, candidate, *, candidate_adjoints=30, check_archived=None):
        from PIL import Image
        from modules import main_single
        from modules.diffusion_model import ImageNetDiffusionModel
        from utils import diag_a152_dps_depth_confirmation as timing

        size = 32
        pin = runner.git('rev-parse', 'HEAD')
        identity = dict(commit=pin, tree=runner.git('rev-parse', 'HEAD^{tree}'), baseline=runner.BASE)
        experiment.validate_identity(SimpleNamespace(preset=experiment.PRESET), identity, runner.git)
        reference = runner.rules.read(experiment.REFERENCE)
        quality = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.04)
        build_operator = driver.runtime.make_operator
        init_model = ImageNetDiffusionModel.__init__
        tensor_to = torch.Tensor.to

        def cpu_operator(case, device, mask=None, size=size, kernel=None):
            self.assertIn(device, ('cpu', 'cuda:0'))
            return build_operator(case, 'cpu', mask=mask, size=size, kernel=kernel)

        def cpu_tensor(tensor, *args, **kwargs):
            if args and isinstance(args[0], str) and args[0] == 'cuda:0':
                args = ('cpu', *args[1:])
            return tensor_to(tensor, *args, **kwargs)

        def init_cpu_model(model, ckpt_path, device):
            self.assertEqual(device, 'cuda:0')
            init_model(model, ckpt_path, 'cpu')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = np.random.default_rng(162).integers(0, 256, (size, size, 3), dtype=np.uint8)
            image = root/'fixture.png'
            Image.fromarray(raw).save(image)
            image_id = p0.file_id(image)
            truth = main_single.load_image_as_tensor(image, (size, size))
            kernel_path = root/'motion_kernel.npy'
            kernel = kernel_array()
            np.save(kernel_path, kernel, allow_pickle=False)
            cells = []
            cpu_observations = {}
            for _, task in driver.PRESETS[driver.PRESET]:
                sr = task == 'super_resolution'
                case = dict(dataset='imagenet', task=task, image_id='00000', seed=1000,
                            measurement_seed=1000 if sr else 601000, image=image_id['path'], sigma=.05,
                            key=f'imagenet_{task}_00000_s1000', image_sha256=image_id['sha256'],
                            grid=runner.rules.grid()[::-1], historical_quality=dict(scalar=quality, K1=quality))
                op = build_operator(case, 'cpu', size=size, kernel=None if sr else kernel)
                ledger = {}
                with driver.operator_ledger(op, ledger):
                    mean = op.H(truth)
                    cpu_gate = p0.operator_gate(op, truth)
                cpu_observations[case['key']] = dict(cpu_gate, ledger=ledger)
                noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(case['measurement_seed']))
                payload = dict(y=mean + .05 * noise, mean=mean, mask=None, standard_noise=noise)
                archive = None
                if not sr:
                    y_path = root/'motion_y.pt'
                    torch.save({'y': payload['y']}, y_path)
                    archive = case['frozen_y_archive'] = p0.file_id(y_path)
                meta = {name: p0.tensor_id(value) if value is not None else None for name, value in payload.items()}
                meta.update(effective_measurements=mean.numel(), origin='fixture', archive=archive)
                driver.paired.store_observation(root, case, payload, meta)
                source = reference['sr' if sr else 'motion']
                cells.append(dict(dataset='imagenet', name=f'imagenet_{task}', cases=[case],
                                  kernel=None if sr else p0.file_id(kernel_path),
                                  sampler=p0.config(task, size=size), replay=None, scalar_replay=None,
                                  reference={key: source[key] for key in ('archive_commit', 'execution_commit')}))

            parent = root/'P0'
            sr_case, motion_case = (cell['cases'][0] for cell in cells)
            parent_case = {key: sr_case[key] for key in ('key', 'image_sha256', 'seed', 'measurement_seed', 'sigma')}
            runner.rules.write(parent/'resolved_config.json', dict(
                code=dict(commit='e87e714d248b6ecb9594c745416c5fe967f31570'),
                cases=[parent_case, {'key':'imagenet_inpainting_00000_s1000'}]))
            runner.rules.write(parent/'status.json', {'status':'complete'})
            parent_case_dir = parent/'cases'/parent_case['key']
            parent_case_dir.mkdir(parents=True)
            prefix = parent_case_dir/'prefix.pt'
            torch.save({}, prefix)
            runner.rules.write(parent_case_dir/'run.json', dict(
                status='complete', case=parent_case, artifacts={'prefix.pt':runner.rules.digest(prefix)}))
            # The historical bug fails here for the actual P0 shape when the motion case is misrouted.
            with self.assertRaisesRegex(ValueError, 'Expected one A161 P0 parent case imagenet_motion'):
                driver.imagenet_artifacts(parent, motion_case)

            config = dict(code=identity, preset=driver.PRESET, cells=cells, checkpoints={'imagenet': image_id},
                          models={'imagenet': ImageNetDiffusionModel.MODEL_CONFIG}, model_library={},
                          software={'torch': str(torch.__version__)}, imagenet_parent=str(parent),
                          **{candidate: experiment.CONTROLS})
            config_path = root/'resolved_config.json'
            runner.rules.write(config_path, config)
            runner.rules.write(root/'status.json', dict(status='preflight_passed', wall_seconds=1.,
                                                       config_sha256=runner.rules.digest(config_path)))
            runner.rules.write(root/'gate.json', dict(preflight='passed',
                               metrics=dict(backbone=image_id, calibration=image_id),
                               cpu_observations=cpu_observations))
            argv = ['entry', stage, 'run', '--root', tmp, '--pin', pin,
                    '--preset', driver.PRESET, '--gpu', '1']
            network = Network()
            network.register_parameter('weight', torch.nn.Parameter(torch.tensor(1.)))
            load_image = main_single.load_image_as_tensor
            with (
                patch('sys.argv', argv),
                patch.object(runner, 'code_identity', return_value=dict(identity)),
                patch.object(runner, 'admitted', return_value={'uuid': 'fixture-gpu'}),
                patch.object(main_single, 'load_image_as_tensor', side_effect=lambda path: load_image(path, (size,size))),
                patch.object(p0, 'model_library', return_value={}),
                patch.object(p0, 'metrics', side_effect=lambda *_: dict(quality)),
                patch.object(driver.runtime, 'make_operator', side_effect=cpu_operator),
                patch.object(experiment, 'imagenet_artifacts', wraps=driver.imagenet_artifacts) as parent_read,
                patch.object(experiment, 'verify_budget') as budget,
                patch.object(ImageNetDiffusionModel, '__init__', init_cpu_model),
                patch.object(ImageNetDiffusionModel, '_load_model', return_value=network),
                patch.object(torch.Tensor, 'to', cpu_tensor),
                patch.multiple(torch.cuda, reset_peak_memory_stats=lambda: None, empty_cache=lambda: None,
                               max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0,
                               get_rng_state_all=lambda: []),
                patch.object(timing, 'foreign_gpu_pids', return_value=[]),
            ):
                runner.main()
            parent_read.assert_called_once()
            self.assertEqual(parent_read.call_args.args[1]['key'], sr_case['key'])
            rows, total = budget.call_args.args
            self.assertEqual((len(rows), total['forwards'], total['optimizer_backward_completed']), (2, 720, 24))
            self.assertIsNotNone(rows[0]['pairing']['parent_prefix_diagnostic'])
            self.assertIsNone(rows[1]['pairing']['parent_prefix_diagnostic'])
            self.assertTrue(rows[1]['replay_scope'].startswith('A114 archive'))
            self.assertEqual(rows[1]['observation']['archive'], motion_case['frozen_y_archive'])
            self.assertTrue(all(item['passed'] for row in rows for item in row['historical_replay'].values()))
            for row in rows:
                is_sr = row['case']['task'] == 'super_resolution'
                phase = row['counts']
                adjoints = [30, 60, candidate_adjoints]
                self.assertEqual([phase[arm]['base_adjoint_actions'] for arm in experiment.ARMS], adjoints)
                self.assertEqual([phase[arm]['physical_vjp_completed'] for arm in experiment.ARMS],
                                 adjoints if is_sr else [0, 0, 0])
                self.assertEqual([phase[arm]['resizer_backward_replays'] for arm in experiment.ARMS],
                                 [29]*3 if is_sr else [0]*3)
                self.assertEqual(phase['scalar']['base_H_actions'], 91)
                self.assertLessEqual(phase[candidate]['base_H_actions'], 211)
                print(stage, 'production CPU', row['case']['task'],
                      {arm: [phase[arm][field] for field in ('base_H_actions', 'base_adjoint_actions',
                          'physical_backend_forwards', 'resizer_backward_replays', 'physical_vjp_completed')]
                       for arm in experiment.ARMS}, flush=True)
                for arm in experiment.ARMS:
                    self.assertEqual([phase[arm][key] for key in ('forwards', 'optimizer_backward_completed',
                                     'input_vjp_attempts', 'input_jvp_attempts')], [30, 1, 0, 0])
                if check_archived is not None:
                    check_archived(root, row, size, cells[0 if is_sr else 1], kernel, network)
            panel = [dict(row, case=dict(row['case'], image_id=image)) for row in rows for image in experiment.IMAGES]
            experiment.verify_budget(panel, {key: 10 * value for key, value in total.items()})
            report = runner.rules.read(root/'summary.json')
            self.assertEqual((report['completed_cases'], report['phase']), (2, 'verify_budget'))
            self.assertGreater(report['completed_sampling_seconds'], 0.)
            self.assertLess(report['completed_sampling_seconds'], report['total_experiment_seconds'])
            self.assertEqual(tuple(report['offline_operator_totals']['cpu'].values()), (8, 4, 7, 6, 6))
            self.assertEqual(tuple(report['offline_operator_totals']['target'].values()), (8, 8, 11, 10, 10))
            self.assertEqual(len(list((root/'representative').glob('*.png'))), 6)
            csv_rows = list(csv.DictReader((root/'paired_per_image.csv').read_text().splitlines()))
            self.assertEqual([int(row[f'{candidate}_resizer_backward_replays']) for row in csv_rows], [29, 0])
            summary = (root/'SUMMARY.txt').read_text()
            self.assertIn('Resizer backward replays', summary)
            self.assertIn('Offline gates H / Ht', summary)

    def test_motion_screen_preserves_each_historical_k1_gain(self):
        def row(p, s, l):
            return {key: dict(mean_delta=v, wins=10, worst={'delta': v})
                    for key, v in zip(driver.QUALITY, (p, s, l))}

        hist = dict(psnr=.64, ssim=.03, lpips=-.04)
        pairs = {'subband_minus_scalar': row(.61, .028, -.038), 'K1_minus_scalar': row(.63, .03, -.04)}
        self.assertEqual(driver.screen('motion_deblur', pairs, hist, True, 10, 1.02), 'candidate')
        for value in ((.5, .028, -.038), (.61, .026, -.038), (.61, .028, -.035)):
            pairs['subband_minus_scalar'] = row(*value)
            self.assertEqual(driver.screen('motion_deblur', pairs, hist, True, 10, 1.02), 'below_screen')
