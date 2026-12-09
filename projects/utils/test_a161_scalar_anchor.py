"""CPU regression for native db4 K1, exact fallback, and device boundaries."""
import math
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from modules.diffusion_model import BaseDiffusionModel
from modules.main_single import load_image_as_tensor
from modules.wavelet import OrthogonalDWT2D
from modules.zaps_algorithm import ZAPS, build_irregular_timesteps
from utils import a161_anchor_runtime as rt
from utils import a161_imagenet as p0
from utils import diag_a161_scalar_anchor as driver
from utils import diag_a161_paper_table_completion as runner
from utils import equal_nfe_feedback_runtime_r3 as repaired
from utils import shared_prefix_feedback_runtime as native
from utils.a161_anchor import Anchor, audit_tensor_pair, audit_tree


class Network(torch.nn.Module):
    def forward(self, x, t):
        return .045 * x + t.to(x.dtype).reshape(-1, 1, 1, 1) * .00001


class Model(BaseDiffusionModel):
    def _load_model(self):
        return Network().to(self.device)


def harness(dataset, task, device='cpu'):
    case = dict(dataset=dataset, task=task, image_id='00000', seed=1000, mask_seed=17)
    config = dict(native.rules.configuration(task, 16, 1), num_steps=3, schedule=[1, 1, 1])
    case['grid'] = build_irregular_timesteps(1000, config['schedule']).tolist()[::-1]
    kernel = np.zeros((61, 61), np.float32)
    kernel[30, 29:32] = [.2, .6, .2]
    op = rt.make_operator(case, device, kernel=kernel, size=16)
    return case, config, op, Model('synthetic', device)


class ScalarAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_config_bounds(self):
        self.assertEqual(Anchor(), Anchor(.1, .5))
        for damping, radius in ((0, .5), (-1, .5), (float('inf'), .5), (.1, 0), (.1, 2), (.1, float('nan'))):
            with self.subTest(damping=damping, radius=radius), self.assertRaises(ValueError):
                Anchor(damping, radius)

    def test_unconstrained_kkt(self):
        eta, row = Anchor().step(2., 5., 1., 100.)
        self.assertAlmostEqual(eta, .4)
        self.assertEqual(row['damping_lambda'], .5)
        self.assertFalse(row['radius_hit'])
        self.assertEqual(row['kkt_multiplier'], 0.)

    def test_active_kkt(self):
        eta, row = Anchor().step(.00001, .00001, 4., 1.)
        self.assertEqual(eta, .25)
        self.assertTrue(row['radius_hit'])
        self.assertAlmostEqual((.00001 + row['damping_lambda']) * eta + row['kkt_multiplier'], 1.)

    def test_actual_candidate_radius_and_exact_coordinate_guard(self):
        p = torch.tensor([1., 1., 8.]); gradient = torch.tensor([1., 1., 0.])
        good = p - .1 * gradient
        self.assertIsNone(Anchor().audit_candidate(p, gradient, good, p, good)[1])
        corrupted = good.clone(); corrupted[2] += .01
        self.assertEqual(Anchor().audit_candidate(p, gradient, corrupted, p, good)[1], 'NULL_COORDINATE_CHANGED')
        self.assertEqual(Anchor().audit_candidate(p, gradient, good, p, p * 2)[1], 'TRUST_RADIUS_REJECTED')

    def test_legacy_prefix_diagnostic_mixed_device_and_repaired_cpu_boundary(self):
        cpu = torch.ones(2)
        with self.assertRaisesRegex(RuntimeError, 'device'):
            cpu.double() - torch.empty(2, device='meta').double()

        class DeviceAwareAdamMoment:
            def detach(self):
                return self

            def cpu(self):
                return cpu.clone()

        student = DeviceAwareAdamMoment()
        self.assertTrue(audit_tensor_pair(cpu, student)['exact'])
        self.assertTrue(rt.all_exact(audit_tree({'state': {0: {'exp_avg': cpu}}},
                                                {'state': {0: {'exp_avg': cpu.clone()}}})))

    def test_real_resizer_and_dwt_construction_on_meta(self):
        case, config, op, model = harness('imagenet', 'super_resolution', 'meta')
        sampler = ZAPS(model, op, **config)
        for param in (*op.down_sample.weights, *op.down_sample.field_of_view):
            self.assertEqual(param.device.type, 'meta')
        self.assertTrue(all(param.dtype == torch.long for param in op.down_sample.field_of_view))
        optim = torch.optim.Adam([sampler.zeta, sampler.D], lr=sampler.lr)
        y = torch.zeros((1, 3, 4, 4), device='meta')
        initial = torch.zeros((1, 3, 16, 16), device='meta')
        rt.check_sampler(sampler, y, initial, optim)
        with self.assertRaisesRegex(ValueError, 'observation is on cpu'):
            rt.check_sampler(sampler, torch.zeros(y.shape), initial, optim)
        sampler.dwt = OrthogonalDWT2D(level=1)
        with self.assertRaisesRegex(ValueError, 'dwt.h is on cpu'):
            rt.check_sampler(sampler, y, initial, optim)

    def test_mask_cache_is_transferred_and_checked(self):
        case = dict(dataset='ffhq', task='inpainting', mask_seed=17)
        mask = torch.ones((1, 1, 16, 16))
        op = rt.make_operator(case, 'meta', mask=mask, size=16)
        self.assertEqual(op._mask_cache.device.type, 'meta')
        op._mask_cache = mask
        with self.assertRaisesRegex(ValueError, 'mask is on cpu'):
            rt.assert_operator(op, 'meta')

    def test_unavailable_cuda_stops_before_inventory(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(ValueError, 'CUDA unavailable'):
                runner.admitted('0', 'imagenet')

    def test_image_net_real_sr_prefix_and_three_native_arms(self):
        self.check_case('imagenet', 'super_resolution')

    def test_ffhq_legacy_mapping_and_exact_proxy_adjoint(self):
        self.check_case('ffhq', 'super_resolution')

    def test_ffhq_mask_prefix_and_three_native_arms(self):
        self.check_case('ffhq', 'inpainting')

    def test_ffhq_motion_prefix_and_three_native_arms(self):
        self.check_case('ffhq', 'motion_deblur')

    def check_case(self, dataset, task):
        case, config, op, model = harness(dataset, task)
        seed = torch.Generator().manual_seed(79)
        truth = torch.randn((1, 3, 16, 16), generator=seed) * .3
        y = op.H(truth)
        y = y + .05 * torch.randn(y.shape, generator=seed)
        case['key'] = f'{dataset}_{task}'
        mask = getattr(op, '_mask_cache', None)
        measured = int(mask.sum()) * 3 if mask is not None else y.numel()
        kernel = getattr(op, 'kernel', None)
        if kernel is not None:
            kernel = kernel.reshape(61, 61).numpy()
        adapter = rt.PresetCase(dict(sampler=config), case, Anchor())
        with tempfile.TemporaryDirectory() as folder, patch.object(p0, 'metrics', return_value=dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.04)):
            report = p0.sample_case(case, Path(folder), truth, dict(y=y, mask=mask), model,
                                    dict(effective_measurements=measured), kernel=kernel, experiment=adapter)
        self.assertEqual(set(adapter.outputs), set(driver.ARMS))
        self.assertEqual(report['counts']['prefix']['forwards'], 27)
        self.assertEqual(sum(r['forwards'] for r in report['counts'].values()), 36)
        self.assertEqual(sum(r['optimizer_backward_completed'] for r in report['counts'].values()), 12)
        parent = rt.anchored_update(None)
        z = ZAPS(model, op, **config)
        q = torch.randn(truth.shape, generator=seed) * .1
        q.requires_grad_()
        clean, alpha = torch.zeros_like(truth), torch.tensor(.5)
        counts = dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0)
        args = z, op, clean, q, y, alpha, .05
        exact, _, legacy_counts = repaired.exact_diagonal_with_native_straight_through(*args, dict(counts))
        audited, _, new_counts = parent(*args, dict(counts))
        self.assertTrue(torch.equal(audited, exact))
        self.assertEqual(new_counts, legacy_counts)
        for point in adapter.traces['anchored_K1']:
            self.assertLessEqual(point['relative_displacement'], .5 + 64 * 2**-23)
            self.assertLessEqual(point['proxy_final'], point['scalar_proxy_linear'] + 128 * 2**-23 * max(1., point['scalar_proxy_linear']))

    def test_zero_anchor_exact_fallback_and_native_gradient_bridge(self):
        case, config, op, model = harness('imagenet', 'super_resolution')
        z = ZAPS(model, op, **config)
        q = torch.randn(1, 3, 16, 16, requires_grad=True)
        clean = torch.zeros_like(q)
        with p0.phase_counters(model, op) as counters:
            delta, row, _ = rt.anchored_update(Anchor())(z, op, clean, q, torch.zeros((1, 3, 4, 4)),
                torch.tensor(.5), .05, dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0))
        self.assertEqual(row['fallback_reason'], 'ZERO_ANCHOR')
        self.assertTrue(torch.equal(delta, row['scalar']['gamma'] * q))
        self.assertEqual((counters['base_H_actions'], counters['base_adjoint_actions'], counters['physical_backend_forwards']), (3, 0, 3))
        delta.sum().backward()
        self.assertTrue(torch.equal(q.grad, torch.ones_like(q)))

    def test_measured_proxy_rejection_scalar_fallback_has_no_retry(self):
        _, config, op, model = harness('ffhq', 'motion_deblur')
        z = ZAPS(model, op, **config)
        rng = torch.Generator().manual_seed(55)
        q = .3 * torch.randn((1, 3, 16, 16), generator=rng)
        clean = torch.zeros_like(q)
        alpha = torch.tensor(.5)
        y = op.H(q / alpha.sqrt()) + .15 * torch.randn(q.shape, generator=rng)
        h = op.H
        calls = []

        def bad_returned_candidate(x):
            calls.append(x)
            return h(x) if len(calls) != 5 else h(x) + 10

        with patch.object(op, 'H', bad_returned_candidate):
            delta, row, _ = rt.anchored_update(Anchor())(z, op, clean, q, y, alpha, .05,
                dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0))
        self.assertEqual(len(calls), 5)
        self.assertEqual(row['fallback_reason'], 'PROXY_REJECTED')
        self.assertTrue(torch.equal(delta, row['scalar']['gamma'] * q))

    def test_regenerated_observation_is_paired_and_reproducible(self):
        kernel = np.zeros((61, 61), np.float32)
        kernel[30, 29:32] = [.2, .6, .2]
        for dataset, task, psf in (('imagenet', 'super_resolution', None), ('ffhq', 'inpainting', None),
                                   ('ffhq', 'super_resolution', None), ('ffhq', 'motion_deblur', kernel)):
            case = dict(dataset=dataset, task=task, measurement_seed=1020, mask_seed=2001020, key='fixture')
            truth = torch.ones((1, 3, 256, 256)) * .4
            before = torch.get_rng_state().clone()
            if dataset == 'imagenet':
                a, first, _ = p0.observation(case, truth)
                b, second, _ = p0.observation(case, truth)
            else:
                a, first = driver.observation(case, truth, psf, 'cpu', counts := {})
                b, second = driver.observation(case, truth, psf, 'cpu', {})
                self.assertEqual(counts['H'], 1)
            self.assertEqual(first, second)
            self.assertTrue(torch.equal(a['y'], b['y']))
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(a['mask'] is not None, task == 'inpainting')
            self.assertEqual(first['mask'], p0.tensor_id(a['mask']) if a['mask'] is not None else None)

    def test_accepted_step_inherits_nonzero_true_null_component(self):
        from types import SimpleNamespace
        from utils.equal_nfe_feedback_runtime import diagonal_update

        spectrum = torch.tensor([1., .25, 0.], dtype=torch.float64)
        op = SimpleNamespace(H=lambda x: x*spectrum, transpose=lambda y: y*spectrum)
        wave = SimpleNamespace(analysis=lambda x: x, synthesis=lambda x: x)
        q = torch.tensor([1., .7, -8.], dtype=torch.float64)
        residual = torch.tensor([1., -.3, 0.], dtype=torch.float64)
        delta, row, _ = diagonal_update(SimpleNamespace(dwt=wave), op, torch.zeros_like(q), q, residual,
                                        torch.tensor(1., dtype=q.dtype), .05,
                                        dict(module_dwt_analysis=0, module_dwt_synthesis=0, module_adjoint_actions=0),
                                        anchoring=Anchor())
        self.assertEqual(row['status'], 'ANCHORED_ACCEPTED')
        self.assertTrue(torch.equal(delta[2], row['scalar']['gamma'] * q[2]))

    def test_joint_screen_requires_two_full_matching_presets(self):
        def report(preset):
            return dict(preset=preset, status='complete', study_identity={'code': 'a', 'anchor': .1},
                        groups={'_'.join(cell): dict(pairs=10, noninferior_direction=True, motion_preserved=True,
                                                   all_fallback=False, all_quality_tied=False)
                                for cell in driver.PRESETS[preset]})
        a, b = report('sr'), report('boundary_blur')
        self.assertEqual(driver.screen([a,b], joint=True), 'passed')
        self.assertEqual(driver.screen([a], joint=True), 'incomplete')
        b['groups']['ffhq_motion_deblur']['motion_preserved'] = None
        self.assertEqual(driver.screen([a,b], joint=True), 'motion_retention_indeterminate')
        b['study_identity']['anchor'] = .2
        self.assertEqual(driver.screen([a,b], joint=True), 'identity_mismatch')

    def test_missing_parent_pt_keeps_all_four_fingerprints_and_checks_regeneration(self):
        case = dict(dataset='imagenet', task='super_resolution', key='image', image_sha256='synthetic',
                    seed=1000, measurement_seed=1000, sigma=.05, mask_seed=None)
        truth = torch.ones((1, 3, 32, 32)) * .4
        _, first, _ = p0.observation(case, truth)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root/'resolved_config.json'
            config.write_text(json.dumps(dict(code=dict(commit='e87e714d248b6ecb9594c745416c5fe967f31570'),
                                              cases=[dict(case, observation=first)])))
            (root/'status.json').write_text('{"status":"complete"}')
            parent = driver.imagenet_artifacts(root, case)
            self.assertNotIn('observation', parent)
            self.assertEqual(set(parent['observation_fingerprints']), {'y', 'mean', 'standard_noise', 'mask'})
            driver.verify_parent_observation(first, parent)
            for name in parent['observation_fingerprints']:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, f'parent {name} fingerprint differs'):
                    driver.verify_parent_observation(dict(first, **{name: 'changed'}), parent)
            self.assertEqual(driver.imagenet_artifacts(root/'absent', case), {})

    def test_prepare_checks_and_uses_saved_imagenet_observation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = root/'00000.png'
            Image.new('RGB', (256, 256), (97, 140, 153)).save(image)
            case = dict(dataset='imagenet', task='super_resolution', key='imagenet_super_resolution_00000_s1000',
                        image=str(image), image_sha256=p0.file_id(image)['sha256'], seed=1000,
                        measurement_seed=1000, sigma=.05, mask_seed=None)
            parent = root/'parent'
            archive = parent/'observations'/f'{case["key"]}.pt'
            archive.parent.mkdir(parents=True)
            (parent/'status.json').write_text('{"status":"complete"}')
            rebuilt, fingerprints, _ = p0.observation(case, load_image_as_tensor(str(image)))
            self.assertIsNone(rebuilt['mask'])
            args = SimpleNamespace(preset='sr', imagenet_checkpoint=str(image), imagenet_parent=str(parent))
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps({'imagenet': {'checkpoint': p0.file_id(image)}}))
            variants = {
                'identical': (rebuilt, None),
                'mask_added': (dict(rebuilt, mask=torch.ones(1)), 'mask'),
                'y_set_to_none': (dict(rebuilt, y=None), 'y'),
                'mask_missing': ({k: v for k, v in rebuilt.items() if k != 'mask'}, 'keys'),
            }
            for name in ('y', 'mean', 'standard_noise'):
                variants[f'{name}_changed'] = (dict(rebuilt, **{name: rebuilt[name] + 1}), name)

            for label, (saved, mismatch) in variants.items():
                with self.subTest(archive=label):
                    torch.save(saved, archive)
                    parent_case = dict(case, observation=dict(fingerprints, artifact=p0.file_id(archive)))
                    (parent/'resolved_config.json').write_text(json.dumps(dict(
                        code=dict(commit='e87e714d248b6ecb9594c745416c5fe967f31570'), cases=[parent_case])))
                    run = root/label
                    run.mkdir()
                    gates, execution = {}, {}
                    with (patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}),
                          patch.object(driver, 'MANIFEST', manifest),
                          patch.object(driver, 'configured_cells', return_value=[dict(
                              dataset='imagenet', kernel=None, cases=[dict(case)])]),
                          patch.object(p0, 'archived_regression', return_value=({}, {})),
                          patch.object(p0, 'model_library', return_value={}),
                          patch.object(p0, 'metric_gate', return_value={})):
                        if mismatch is not None:
                            with self.assertRaisesRegex(ValueError, rf'archived ImageNet observation.*\b{mismatch}\b'):
                                driver.prepare(args, run, gates, execution, {})
                            self.assertFalse((run/'observations').exists())
                            failed = json.loads((run/'gate.json').read_text())['cpu_observations'][case['key']]
                            self.assertEqual(failed['status'], 'failed')
                            self.assertEqual(failed['operator_gate_status'], 'passed')
                            self.assertTrue(failed['cost_is_lower_bound'])
                            self.assertEqual(failed['ledger'], dict(H=4, Ht=2, backend_H=7, physical_vjp=4,
                                                                    physical_vjp_completed=4))
                            continue
                        driver.prepare(args, run, gates, execution, {})

                    self.assertIsNone(execution['active_case'])
                    self.assertIn(case['key'], gates['cpu_observations'])
                    self.assertEqual(gates['cpu_observations'][case['key']]['ledger'],
                                     dict(H=4, Ht=2, backend_H=7, physical_vjp=4, physical_vjp_completed=4))
                    config = json.loads((run/'resolved_config.json').read_text())
                    frozen = config['cells'][0]['cases'][0]
                    self.assertEqual(frozen['observation']['origin'], 'archive')
                    self.assertEqual(frozen['observation']['archive'], p0.file_id(archive))
                    reloaded = runner.checked_observation(frozen)
                    self.assertIsNone(reloaded['mask'])
                    for name in ('y', 'mean', 'standard_noise'):
                        self.assertTrue(torch.equal(reloaded[name], rebuilt[name]))

    def test_offline_probe_keeps_attempt_when_physical_vjp_raises(self):
        op = p0.operator(dict(task='super_resolution'), 'cpu', size=32)
        ledger = {}
        with patch('torch.autograd.grad', side_effect=ValueError('injected physical VJP failure')), \
                driver.operator_ledger(op, ledger):
            with self.assertRaisesRegex(ValueError, 'injected physical VJP failure'):
                p0.operator_gate(op, torch.zeros((1, 3, 32, 32)))
        self.assertEqual(ledger, dict(H=1, Ht=1, backend_H=2, physical_vjp=1, physical_vjp_completed=0))

    def test_failed_preflight_is_explicit_and_writes_header_only_csv(self):
        with tempfile.TemporaryDirectory() as root:
            driver.summarize(Path(root), dict(status='incomplete', phase='cpu_preflight'), [], {})
            self.assertEqual(len((Path(root)/'paired_per_image.csv').read_text().splitlines()), 1)
            self.assertIn('incomplete', (Path(root)/'SUMMARY.txt').read_text())

    def test_paired_summary_counts_wins_ties_losses_and_orients_lpips(self):
        rows = []
        for index, sign in enumerate((-1, 0, 2)):
            rows.append(dict(image=str(index), metrics=dict(scalar=dict.fromkeys(driver.METRICS, 0.),
                             K1=dict.fromkeys(driver.METRICS, float(sign)))))
        result = driver.paired(rows, 'K1', 'scalar')
        self.assertEqual([result['psnr'][k] for k in ('wins', 'ties', 'losses')], [1, 1, 1])
        self.assertEqual(result['psnr']['worst']['image'], '0')
        self.assertEqual(result['lpips']['worst']['image'], '2')
        self.assertTrue(all(math.isfinite(value) for value in result['lpips']['interval_95']))


if __name__ == '__main__':
    unittest.main()
