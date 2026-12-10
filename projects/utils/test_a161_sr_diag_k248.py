"""CPU coverage for the standard physical depth rule and A161d sampler wiring."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from utils import a161_imagenet as p0
from utils import a161_sr_diag_k248 as depth
from utils import diag_a161_paper_table_completion as runner
from utils import diag_a161_sr_diag_k248 as driver
from utils import equal_nfe_feedback_runtime as closed
from utils.test_a161_scalar_anchor import Network, harness


def controls():
    return dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0)


class PhysicalDepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def solve(self, spectrum, q, r, cap, adjoint=None):
        spectrum, q, r = [torch.tensor(x, dtype=torch.float64) for x in (spectrum, q, r)]
        q.requires_grad_()
        operator = SimpleNamespace(H=lambda x: x * spectrum, transpose=adjoint or (lambda x: x * spectrum))
        wave = SimpleNamespace(analysis=lambda x: x, synthesis=lambda x: x)
        zaps = SimpleNamespace(dwt=wave, device='cpu')
        clean, alpha = torch.zeros_like(q), torch.tensor(1., dtype=q.dtype)
        args = zaps, operator, clean, q, r, alpha, .05
        delta, row, counts = depth.solve(*args, controls(), cap)
        return delta, row, counts, args

    def test_depth_preserves_projection_support_and_exact_a161_k1_first_step(self):
        s, q, r = [1., .25, 0., .2], [1., .7, -8., 0.], [1., -.3, 0., 2.]
        delta1, row1, _, args = self.solve(s, q, r, 1)
        old_delta, old, _ = closed.diagonal_update(*args, controls(), audit=True)
        self.assertTrue(torch.equal(delta1, old_delta))
        self.assertEqual(row1['step_sizes'], [old['eta']])
        self.assertEqual(row1['proxy'], [old['proxy_initial'], old['proxy_final']])
        for cap in (2, 4, 8):
            with self.subTest(cap=cap):
                delta, row, counts, args = self.solve(s, q, r, cap)
                self.assertEqual(row['stop'], 'budget_exhausted')
                self.assertEqual(row['updates'], cap)
                self.assertEqual(row['gradient_checks'], cap + 1)
                self.assertEqual(counts['module_dwt_synthesis'], 1 + 2 * cap)
                self.assertEqual(counts['module_adjoint_actions'], cap + 1)
                self.assertEqual(row['proxy'][:2], row1['proxy'])
                self.assertEqual(float(delta[3]), 0.)
                self.assertEqual(float(delta[2]), row['scalar']['gamma'] * q[2])
                expected = .5 * (args[1].H(delta.detach()) - row['physical_weight'] * args[4]).square().sum()
                self.assertAlmostEqual(float(expected), row['proxy'][-1])
                delta.sum().backward()
                self.assertTrue(torch.equal(args[3].grad, torch.ones_like(delta)))
                _, work = depth.expected_work([row], cap)
                self.assertEqual(work['stops'], {'budget_exhausted': 1})

    def test_zero_target_short_circuits_but_positive_target_with_clipped_ray_continues(self):
        zero, row, counts, _ = self.solve([1., .2], [1., 1.], [0., 0.], 4)
        self.assertEqual(row['stop'], 'zero_target')
        self.assertEqual(counts, controls())
        self.assertTrue(torch.equal(zero, torch.zeros_like(zero)))
        self.assertEqual(depth.expected_work([row], 4)[0]['base_H_actions'], 4)
        delta, row, _, _ = self.solve([1., .2], [1., 1.], [-1., -.5], 4)
        self.assertEqual(row['scalar']['gamma'], 0.)
        self.assertGreater(row['scalar']['weight'], 0.)
        self.assertGreater(row['updates'], 0)
        self.assertFalse(torch.equal(delta, torch.zeros_like(delta)))

    def test_real_resizer_and_db4_refine_nonzero_target_when_ray_is_unresolved(self):
        from modules.wavelet import OrthogonalDWT2D

        op = p0.operator(dict(task='super_resolution'), 'cpu', size=32)
        wave = OrthogonalDWT2D(level=3)
        zaps = SimpleNamespace(dwt=wave, device='cpu')
        gen = torch.Generator().manual_seed(717)
        base_q = torch.randn((1, 3, 32, 32), generator=gen)
        residual = torch.full((1, 3, 8, 8), .20)
        alpha = torch.tensor(1.)
        for label, clean, q in (('cancellation', torch.ones_like(base_q), 1e-10 * base_q),
                                ('tiny_response', torch.zeros_like(base_q), 1e-14 * base_q)):
            with self.subTest(label=label):
                image_response = op.H(clean + q) - op.H(clean)
                energy = float(image_response.double().square().sum())
                if label == 'cancellation':
                    self.assertEqual(energy, 0.)
                else:
                    self.assertGreater(energy, 0.)
                    self.assertLessEqual(energy, 1e-24)
                support = wave.analysis(q) != 0
                self.assertTrue(bool(support.any()))
                delta, row, _ = depth.solve(zaps, op, clean, q, residual, alpha, .05, controls(), 2)
                self.assertFalse(row['scalar']['resolved'])
                self.assertEqual((row['scalar']['gamma'], row['scalar']['weight']), (0., 0.))
                self.assertAlmostEqual(row['physical_weight'], .9375)
                target = row['physical_weight'] * residual.double()
                expected = wave.analysis(op.transpose(-target.float())) * support
                self.assertAlmostEqual(row['gradient_norms'][0], float(expected.double().norm()), places=12)
                self.assertGreater(row['gradient_checks'], 1)
                self.assertGreater(row['updates'], 0)
                self.assertGreater(row['proxy'][0], row['proxy'][-1])
                self.assertGreater(torch.count_nonzero(delta), 0)
                _, work = depth.expected_work([row], 2)
                self.assertNotIn('zero_target', work['stops'])

    def test_criterion_zero_gradient_and_zero_curvature_have_distinct_ledgers(self):
        _, row, _, _ = self.solve([1., 1.], [1., 1.], [2., -1.], 1)
        self.assertEqual((row['stop'], row['updates'], row['gradient_checks']),
                         ('criterion_met', 1, 2))
        _, row, _, _ = self.solve([1., 1.], [1., 1.], [1., 1.], 8)
        self.assertEqual((row['stop'], row['updates'], row['gradient_checks']),
                         ('zero_initial_gradient', 0, 1))
        _, row, _, _ = self.solve([1., 0.], [1., 1.], [1., 1.], 8,
                                  adjoint=lambda x: torch.tensor([0., 1.], dtype=x.dtype))
        self.assertEqual((row['stop'], row['updates'], row['line_probes'], row['candidate_probes']),
                         ('zero_curvature', 0, 1, 0))
        budget, _ = depth.expected_work([row], 8)
        self.assertEqual((budget['base_H_actions'], budget['base_adjoint_actions']), (6, 2))
        with self.assertRaisesRegex(ValueError, 'termination'):
            depth.expected_work([dict(row, stop='criterion_met')], 8)

    def test_roundoff_stops_count_the_probes_already_attempted(self):
        _, _, _, args = self.solve([1., .25], [1., .7], [1., -.3], 2)
        _, op, *_ = args
        forward = op.H
        values = []

        def unchanged_response(x):
            values.append(forward(x))
            return values[2] if len(values) == 5 else values[-1]

        with patch.object(op, 'H', unchanged_response):
            _, observation_stop, _ = depth.solve(*args, controls(), 2)
        with patch('torch.equal', return_value=True):
            _, coefficient_stop, _ = depth.solve(*args, controls(), 2)
        for row, stop, candidates in ((observation_stop, 'no_proxy_decrease', 1),
                                      (coefficient_stop, 'unchanged_candidate', 0)):
            self.assertEqual((row['stop'], row['updates'], row['line_probes'], row['candidate_probes']),
                             (stop, 0, 1, candidates))
            self.assertEqual(depth.expected_work([row], 2)[0]['base_H_actions'], 6 + candidates)

    def test_exact_resizer_solver_probe_counters_match_each_timestep(self):
        case, config, op, model = harness('imagenet', 'super_resolution')
        from modules.zaps_algorithm import ZAPS

        zaps = ZAPS(model, op, **config)
        gen = torch.Generator().manual_seed(43)
        clean = torch.randn((1, 3, 16, 16), generator=gen)
        q = torch.randn(clean.shape, generator=gen) * .1
        para = torch.tensor(.2)
        r = op.H(q) + torch.randn((1, 3, 4, 4), generator=gen) * .4
        for residual in (r, torch.zeros_like(r)):
            with p0.phase_counters(model, op) as raw:
                _, point, manual = depth.solve(zaps, op, clean, q, residual, para, .05, controls(), 8)
            budget, _ = depth.expected_work([point], 8)
            # Budget includes the native path and one terminal loss evaluation.
            self.assertEqual(raw['base_H_actions'], budget['base_H_actions'] - 2)
            self.assertEqual(raw['physical_backend_forwards'], budget['physical_backend_forwards'] - 3)
            for count, phase in (('module_dwt_analysis', 'dwt_analysis'),
                                 ('module_dwt_synthesis', 'dwt_synthesis'),
                                 ('module_adjoint_actions', 'base_adjoint_actions')):
                self.assertEqual(raw[phase], budget[phase] - 1)
                self.assertEqual(raw[phase], manual[count])
            self.assertEqual(raw['physical_vjp_completed'], raw['base_adjoint_actions'])
            self.assertEqual(raw['input_vjp_attempts'], 0)

    def test_projected_db4_gradient_matches_autograd_through_real_resizer(self):
        from modules.wavelet import OrthogonalDWT2D

        case = dict(dataset='imagenet', task='super_resolution')
        wave = OrthogonalDWT2D(level=3)
        op = p0.operator(case, 'cpu', size=32)
        gen = torch.Generator().manual_seed(71)
        clean = torch.randn((1, 3, 32, 32), generator=gen)
        q = torch.randn(clean.shape, generator=gen)
        coeff = wave.analysis(q)
        support = coeff != 0
        support[..., :2, :2] = False
        p = (coeff * .07).detach().requires_grad_()
        scale = .4
        observed = op.H(clean)
        target = torch.randn(observed.shape, generator=gen)
        error = (op.H(clean + wave.synthesis(p * support) / scale) - observed - target).double()
        automatic, = torch.autograd.grad(.5 * error.square().sum(), p)
        projected = wave.analysis(op.transpose(error.detach().float()) / scale) * support
        self.assertLess(p0.rel_error(automatic, projected), 2e-6)
        self.assertEqual(torch.count_nonzero(projected[~support]), 0)

    def test_four_arms_restore_simulated_cuda_rng_and_reject_drift(self):
        case, config, operator, model = harness('imagenet', 'super_resolution')
        case['key'] = 'fixture'
        truth = torch.randn((1, 3, 16, 16), generator=torch.Generator().manual_seed(29)) * .3
        observation = operator.H(truth) + .05
        original_predict = model._predict_eps
        original_snapshot = p0.clock.snapshot
        cuda_state = [torch.tensor([9, 20], dtype=torch.uint8)]
        restores = []

        def restore(states):
            self.assertTrue(all(state.device.type == 'cpu' for state in states))
            restores.append(states[0].clone())
            cuda_state[0] = states[0].clone()

        def predict(*args):
            cuda_state[0] += 1
            return original_predict(*args)

        def snapshot(*args):
            return dict(original_snapshot(*args), cuda_rng=[cuda_state[0].clone()])

        def sample(folder, adapter):
            return p0.sample_case(case, Path(folder), truth, dict(y=observation, mask=None), model,
                                  dict(effective_measurements=observation.numel()), experiment=adapter)

        quality = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.04)
        adapter = depth.SRDepthCase(dict(sampler=config), case)
        with tempfile.TemporaryDirectory() as folder, patch.object(model, '_predict_eps', predict), \
                patch.object(p0.clock, 'snapshot', side_effect=snapshot), \
                patch('torch.cuda.get_rng_state_all', side_effect=lambda: [cuda_state[0].clone()]), \
                patch('torch.cuda.set_rng_state_all', side_effect=restore), patch.object(p0, 'metrics', return_value=quality):
            row = sample(folder, adapter)
            self.assertEqual(len(restores), 4)
            self.assertTrue(all(torch.equal(restores[0], state) for state in restores))
            self.assertEqual(row['pairing']['final_cuda_rng'], [p0.tensor_id(restores[0] + len(case['grid']))])
            self.assertEqual(len(row['pairing']['sr_first_gram_by_arm']), 3)
            self.assertTrue(all(result['matched'] for result in row['pairing']['suffix_rng_by_arm'].values()))
            self.assertEqual([row['counts'][arm]['forwards'] for arm in driver.PHASES], [27, 3, 3, 3, 3])
            self.assertEqual([row['counts'][arm]['optimizer_backward_completed'] for arm in driver.PHASES], [9, 1, 1, 1, 1])
            self.assertEqual(set(adapter.work), set(depth.CAPS))
            row.update(traces=adapter.traces, depth_work=adapter.work, wall_seconds=1.)
            row['observation'].update(y=p0.tensor_id(observation), origin='synthetic')
            report = driver.summary_row(row)
            driver.summarize(Path(folder), dict(status='incomplete', phase='fixture', case=None, wall_seconds=1.),
                             [report], {})
            output = json.loads((Path(folder)/'summary.json').read_text())
            self.assertEqual(output['planned_cases'], 10)
            self.assertEqual(output['paired']['K8_minus_scalar']['psnr']['ties'], 1)
            self.assertEqual(output['quality_screen'], 'incomplete')
            self.assertEqual(len((Path(folder)/'paired_per_image.csv').read_text().splitlines()), 2)

            wrap = adapter.diagonal

            def broken(arm):
                update = wrap(arm)
                if arm != 'K2':
                    return update

                def corrupt(*args):
                    cuda_state[0] += 1
                    return update(*args)

                return corrupt

            with tempfile.TemporaryDirectory() as wrong, patch.object(adapter, 'diagonal', broken):
                with self.assertRaisesRegex(ValueError, 'suffix RNG differs'):
                    sample(wrong, adapter)

    def test_mismatched_measurement_never_passes_identity_gate(self):
        reference = {image: str(i) for i, image in enumerate(driver.IMAGES)}
        cases = [dict(image_id=image, key=image, observation=dict(mask=None, effective_measurements=12288,
                     y=dict(sha256=sha, shape=[1, 3, 64, 64], dtype='float32'))) for image, sha in reference.items()]
        driver.verify_observations(cases, reference)
        cases[4]['observation']['y']['sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, '00004'):
            driver.verify_observations(cases, reference)

    def test_new_stage_freezes_preflight_config_and_reports_production_failure(self):
        candidate = 'd' * 40
        identity = dict(commit=candidate, tree='a' * 40, baseline=runner.BASE)
        source = runner.rules.read(driver.FINGERPRINTS)
        cases = [dict(image_id=image, key=image, observation=dict(mask=None, effective_measurements=12288,
                     y=dict(sha256=sha, shape=[1, 3, 64, 64], dtype='float32')))
                 for image, sha in source['observation_y_sha256'].items()]

        def prepare(_args, root, _gates, _execution, code, presets, card, controls):
            self.assertEqual(presets, driver.PRESETS)
            self.assertEqual(card, driver.CARD)
            runner.rules.write(root/'resolved_config.json',
                               dict(code=code, preset='sr', cells=[dict(cases=cases, sources={})], **controls))

        def git(*args):
            if args[0] == 'merge-base':
                return args[1]
            if '--parents' in args:
                return f'{candidate} {driver.PARENT}'
            return candidate

        def fail(_args, _root, config, gates, execution, experiment):
            self.assertIs(experiment, driver)
            self.assertEqual(config['arms'], list(depth.ARMS))
            self.assertEqual(gates['a161d_observations']['status'], 'passed')
            execution['operation'] = 'target_admission'
            raise ValueError('synthetic admission failure')

        with tempfile.TemporaryDirectory() as folder, patch.object(runner, 'git', side_effect=git), \
                patch.object(runner, 'code_identity', side_effect=lambda: dict(identity)), \
                patch.object(driver.paired_runner, 'prepare_paired', side_effect=prepare):
            root = Path(folder)
            for phase in ('preflight', 'run'):
                args = ['entry', 'sr-diag-k248', phase, '--root', folder, '--pin', candidate]
                with patch('sys.argv', args), patch.object(runner, 'production_p0', side_effect=fail):
                    if phase == 'preflight':
                        runner.main()
                    else:
                        with self.assertRaisesRegex(ValueError, 'admission failure'):
                            runner.main()
            summary = runner.rules.read(root/'summary.json')
            self.assertEqual((summary['status'], summary['phase'], summary['completed_cases']),
                             ('incomplete', 'target_admission', 0))
            self.assertTrue(summary['costs_are_lower_bounds'])
            self.assertIn('synthetic admission failure', (root/'SUMMARY.txt').read_text())

    def test_production_entry_completes_real_sr_depth_driver_on_cpu(self):
        from modules import main_single
        from modules.diffusion_model import ImageNetDiffusionModel
        from utils import diag_a152_dps_depth_confirmation as timing

        size = 16
        task = 'super_resolution'
        pin = runner.git('rev-parse', 'HEAD')
        identity = dict(commit=pin, tree=runner.git('rev-parse', 'HEAD^{tree}'), baseline=runner.BASE)
        driver.validate_identity(SimpleNamespace(preset='sr'), identity, runner.git)
        quality = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.04)
        load_image = main_single.load_image_as_tensor
        init_model = ImageNetDiffusionModel.__init__
        build_operator = driver.runtime.make_operator
        tensor_to = torch.Tensor.to

        def load_small_image(path):
            return load_image(path, (size, size))

        def init_cpu_model(model, ckpt_path, device):
            self.assertEqual(device, 'cuda:0')
            init_model(model, ckpt_path, 'cpu')

        def cpu_operator(case, device, mask=None, size=size, kernel=None):
            return build_operator(case, 'cpu' if device == 'cuda:0' else device,
                                  mask=mask, size=size, kernel=kernel)

        def cpu_tensor(tensor, *args, **kwargs):
            if args and isinstance(args[0], str) and args[0] == 'cuda:0':
                args = ('cpu', *args[1:])
            return tensor_to(tensor, *args, **kwargs)

        network = Network()
        network.register_parameter('weight', torch.nn.Parameter(torch.tensor(1.)))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            asset = root/'fixture.png'
            Image.frombytes('RGB', (size, size), bytes(range(size * size)) * 3).save(asset)
            fingerprint = p0.file_id(asset)
            truth = load_small_image(asset)
            mean = build_operator(dict(dataset='imagenet', task=task), 'cpu', size=size).H(truth)
            noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(161))
            payload = dict(y=mean + .05 * noise, mean=mean, mask=None, standard_noise=noise)
            meta = {name: p0.tensor_id(value) if value is not None else None for name, value in payload.items()}
            meta.update(effective_measurements=mean.numel(), origin='fixture', archive=None, parent_fingerprints=None)
            cases = []
            for image_id in driver.IMAGES:
                case = dict(dataset='imagenet', task=task, image_id=image_id, seed=1000 + int(image_id),
                            key=f'imagenet_{task}_{image_id}', image=fingerprint['path'],
                            image_sha256=fingerprint['sha256'], grid=runner.rules.grid()[::-1], sigma=.05)
                driver.paired_runner.store_observation(root, case, payload, meta)
                cases.append(case)
            cell = dict(dataset='imagenet', name=f'imagenet_{task}', cases=cases, kernel=None,
                        sampler=p0.config(task, size=size), replay={'scalar': quality})
            config = dict(code=identity, preset='sr', cells=[cell], checkpoints={'imagenet': fingerprint},
                          models={'imagenet': ImageNetDiffusionModel.MODEL_CONFIG}, model_library={},
                          software={'torch': str(torch.__version__)}, imagenet_parent=str(root/'parent'),
                          arms=list(driver.ARMS), caps=driver.CAPS, projected_gradient_rtol=depth.GRAD_RTOL)
            config_path = root/'resolved_config.json'
            runner.rules.write(config_path, config)
            runner.rules.write(root/'status.json', dict(status='preflight_passed', wall_seconds=1.,
                                                       config_sha256=runner.rules.digest(config_path)))
            runner.rules.write(root/'gate.json', dict(preflight='passed',
                               metrics=dict(backbone=fingerprint, calibration=fingerprint)))
            argv = ['entry', 'sr-diag-k248', 'run', '--root', folder, '--pin', pin, '--gpu', '1']
            with (
                patch('sys.argv', argv),
                patch.object(runner, 'code_identity', return_value=dict(identity)),
                patch.object(runner, 'admitted', return_value={'uuid': 'fixture-gpu'}) as admission,
                patch.object(main_single, 'load_image_as_tensor', side_effect=load_small_image),
                patch.object(p0, 'model_library', return_value={}),
                patch.object(p0, 'metrics', side_effect=lambda *_: dict(quality)),
                patch.object(driver.runtime, 'make_operator', side_effect=cpu_operator),
                patch.object(ImageNetDiffusionModel, '__init__', init_cpu_model),
                patch.object(ImageNetDiffusionModel, '_load_model', return_value=network),
                patch.object(torch.Tensor, 'to', cpu_tensor),
                patch.multiple(torch.cuda, reset_peak_memory_stats=lambda: None, empty_cache=lambda: None,
                               max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0,
                               get_rng_state_all=lambda: []),
                patch.object(timing, 'foreign_gpu_pids', return_value=[]),
            ):
                runner.main()
            admission.assert_called_once_with('1', 'imagenet')
            report = runner.rules.read(root/'summary.json')
            self.assertEqual((report['status'], report['completed_cases'], report['phase']),
                             ('complete', 10, 'verify_budget'))
            self.assertEqual(report['sampling_totals']['forwards'], 3900)
            self.assertEqual(report['sampling_totals']['optimizer_backward_completed'], 130)
            self.assertEqual(tuple(report['offline_operator_totals']['target'].values()), (13, 42, 56, 44, 44))
            self.assertTrue(report['first_scalar_replay']['00000']['results']['scalar']['passed'])
            self.assertEqual(len(list((root/'representative').glob('*.png'))), 4)
            self.assertEqual(len((root/'paired_per_image.csv').read_text().splitlines()), 11)

    def test_offline_totals_include_completed_and_failed_gate_attempts(self):
        probe = dict(H=3, Ht=2, backend_H=6, physical_vjp=4, physical_vjp_completed=4)
        observation = dict(probe, H=4, backend_H=7)
        repeat = dict(physical_vjp_attempts=4, physical_vjp_completed=4, physical_backend_forwards=4)
        gates = dict(cpu={i: dict(ledger=observation) for i in range(10)},
                     target={i: dict(agreement_calls={'H': 1, 'backend_H': 1}, sr_repeat=dict(costs=repeat))
                             for i in range(10)})
        gates['target'][0]['exact_calls'] = probe
        totals = driver.offline_operator_totals(gates)
        self.assertEqual(tuple(totals['cpu'][key] for key in driver.OFFLINE_COUNTS), (40, 20, 70, 40, 40))
        self.assertEqual(tuple(totals['target'][key] for key in driver.OFFLINE_COUNTS), (13, 42, 56, 44, 44))
        gates['target'][9]['sr_repeat']['costs'] = dict(physical_vjp_attempts=2, physical_vjp_completed=1,
                                                       physical_backend_forwards=2)
        result = driver.offline_operator_totals(gates)['target']
        self.assertEqual(tuple(result[key] for key in driver.OFFLINE_COUNTS), (13, 40, 54, 42, 41))


if __name__ == '__main__':
    unittest.main()
