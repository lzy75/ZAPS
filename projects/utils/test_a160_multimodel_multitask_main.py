"""CPU regression using the actual native sampler loops and frozen A160 ledger."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from DPS.guided_diffusion.nn import checkpoint
from modules.diffusion_model import BaseDiffusionModel, _precompute_diffusion_params
from modules.wavelet import OrthogonalDWT2D
from modules.zaps_algorithm import ZAPS
from utils import a160_ffhq_protocol as protocol
from utils import a160_native_runtime as rt
from utils import diag_a160_multimodel_multitask_main as a160
from utils.diag_learning_rate_ablation import set_seed
from utils.shrink_multitask_runtime import make_operator
from utils.test_dps_multiplier_transfer_runtime import Network


class TinyModel:
    def __init__(self):
        self.device, self.num_steps = 'cpu', 1000
        self.model = Network()
        self.alphas_cumprod = _precompute_diffusion_params()['alphas_cumprod']

    _predict_eps = BaseDiffusionModel._predict_eps


class TinyBlur(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.register_buffer('weights', torch.linspace(.35, .95, 64, device=device).reshape(1, 1, 8, 8))

    def H(self, value):
        return self.weights * value

    transpose = H


def make_case(task, image_id='00020', **extra):
    number = int(image_id)
    return dict(task=task, image_id=image_id, key=f'{task}_{image_id}', sigma=.05, seed=1000 + number,
                measurement_seed=1000 + number, kernel_seed=3000 + number, mask_seed=2001000 + number, **extra)


def tiny_operator(host, case, device, kernel, count=None):
    if host == 'pigdm':
        return rt.native_adapter(host, case['task']).Operator(case['task'], device, size=8,
                                                               seed=case['kernel_seed'], kernel=kernel, count=count)
    if case['task'] in ('inpainting', 'super_resolution'):
        return make_operator(case, device, size=8, kernel=kernel, count=count)
    return TinyBlur(device)


def config(host, task, cases):
    import yaml

    grid, active, _ = rt.panel.schedule(host)
    row = dict(host=host, task=task, size=8, grid=grid, positions=grid if host == 'zaps' else list(active),
               cases=cases)
    if host == 'zaps':
        row['sampler'] = rt.parent.zaps.rules.configuration(task, size=8, level=1)
    elif host == 'dps':
        row.update(dps_root='DPS', sampler=yaml.safe_load((rt.REPO / 'DPS/configs/diffusion_config.yaml').read_text()))
    return row


def direct_native(cfg, case, model, op, y, counts):
    host = cfg['host']
    if host == 'zaps':
        set_seed(case['seed'])
        native = ZAPS(model, op, **cfg['sampler'])
        native.optimize(y, verbose=False)
        return native._last_opt_x0.cpu()
    adapter = rt.native_adapter(host, case['task'])
    if host == 'pigdm':
        return adapter.run('A160-test', model, op, y, case, 'BASE', counts, size=8)[0]
    return adapter.run(model, op, y, case, 'DPS', cfg['sampler'], rt.REPO / 'DPS', counts, size=8)[0]


class A160Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_native_base_paths_and_equal_paired_budgets(self):
        model = TinyModel()
        wave = OrthogonalDWT2D(wave='db4', level=1)
        truth = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
        kernel = np.array([[0., .1, 0.], [.25, .3, .1], [0., .25, 0.]], dtype=np.float32)
        pigdm = rt.native_adapter('pigdm', 'motion_deblur')
        schedule = protocol.cpu_pigdm_schedule()
        with rt.native.dps_reference_scope(), patch.object(rt.parent, 'operator', tiny_operator), \
                patch.object(pigdm, 'original_diffusion', return_value=schedule), redirect_stderr(io.StringIO()):
            for host in rt.HOSTS:
                for task in rt.TASKS:
                    with self.subTest(host=host, task=task):
                        case = make_case(task)
                        cfg = config(host, task, [case])
                        psf = kernel if task.endswith('_deblur') else None
                        op = tiny_operator(host, case, 'cpu', psf)
                        y = rt.observe(op, truth, case)
                        mask = rt.masked_identity(rt.mask_of(op))
                        with rt.counted(model) as count:
                            baseline = direct_native(cfg, case, model, op, y, count)
                        rt.check_budget(cfg, count)
                        arms = {}
                        ledgers = {}
                        for arm in a160.ARMS:
                            with rt.counted(model) as count:
                                arms[arm] = rt.reconstruct(cfg, case, arm, model, wave, y, mask, psf, count)
                            self.assertEqual((count['forwards'], count['input_vjp_completed'],
                                              count['optimizer_backward_completed']), rt.BUDGETS[host])
                            physical = (len(cfg['positions']) if arm == 'OURS' and host != 'pigdm' and
                                        task == 'super_resolution' else 0)
                            self.assertEqual(count['physical_Ht_vjp_completed'], physical)
                            ledgers[arm] = rt.operation_ledger(cfg, arm, count)
                        self.assertEqual(ledgers['BASE']['base'], ledgers['OURS']['base'])
                        self.assertEqual(ledgers['BASE']['extra'], dict.fromkeys(rt.OPERATIONS, 0))
                        ours = ledgers['OURS']
                        positions = len(cfg['positions'])
                        self.assertEqual(ours['selector_H'], {'zaps': 60, 'pigdm': 100, 'dps': 3000}[host])
                        self.assertEqual(ours['extra']['Ht'], positions)
                        self.assertEqual(ours['extra']['DWT_analysis'], 2 * positions)
                        self.assertEqual(ours['K1_H'], 2 * positions + ours['extra']['DWT_synthesis'])
                        self.assertEqual(ours['extra']['H'], ours['selector_H'] + ours['K1_H'])
                        self.assertTrue(torch.equal(baseline, arms['BASE'][0]))
                        self.assertEqual(arms['BASE'][1], arms['OURS'][1])
                        self.assertFalse(torch.equal(arms['BASE'][0], arms['OURS'][0]))
                        self.assertEqual(arms['BASE'][2], [])
                        trace = arms['OURS'][2]
                        self.assertEqual([row['t'] for row in trace], cfg['positions'])
                        self.assertTrue(any(row['updates'] == 1 for row in trace))
                        self.assertTrue(any(0 < row['omega'] < 1 for row in trace))
                        for row in trace:
                            scalar = row['scalar']
                            self.assertEqual(row['gamma'], scalar['gamma'])
                            if scalar['resolved']:
                                self.assertAlmostEqual(row['gamma'], row['omega'] *
                                                       max(0., scalar['residual_response_dot']) / scalar['response_energy'])

    def test_dps_and_pigdm_preflight_use_pinned_actual_sources(self):
        sampler, scales = protocol.dps_config()
        self.assertEqual(sampler['timestep_respacing'], 1000)
        self.assertEqual(scales, {'gaussian_deblur': .3, 'motion_deblur': .3,
                                 'inpainting': .5, 'super_resolution': .3})
        self.assertEqual(protocol.cpu_pigdm_schedule().alphas.device.type, 'cpu')

    def test_native_self_adjoint_h_is_counted_once_and_a149_noise_can_be_shared(self):
        from modules.degradations import get_operator
        from utils import diag_a149_physical_diagonal_confirmation as a149

        counts = {'operator_actions': {}}
        originals = [get_operator('gaussian_deblur', device='cpu') for _ in range(2)]
        case = make_case('gaussian_deblur')
        x = torch.linspace(-1., 1., 192).reshape(1, 3, 8, 8)
        with patch.object(a149, 'operator', return_value=originals[0]):
            measured = rt.measured_operator('zaps', case, 'cpu', None, counts)
        self.assertTrue(torch.equal(measured.H(x), measured.transpose(x)))
        self.assertEqual(counts['operator_actions'], dict(H=1, Ht=1))
        self.assertTrue(torch.equal(rt.observe(measured, x, case), rt.observe(originals[1], x, case)))

    def test_full_resolution_native_operator_and_mask_preflight(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / '00020.png'
            Image.new('RGB', (256, 256), (32, 64, 96)).save(path)
            kernel = np.zeros((61, 61), dtype=np.float32)
            kernel[30, 30], kernel[32, 31] = .53, .47
            for host in rt.HOSTS:
                for task in rt.TASKS:
                    with self.subTest(host=host, task=task):
                        cfg = dict(host=host, task=task, cases=[make_case(task, image=str(path))])
                        psf = kernel if task == 'motion_deblur' else None
                        self.assertLess(protocol.cpu_operator_gate(cfg, psf), 2e-5)

    def test_vjp_rejects_attempt_count_without_observed_completion(self):
        cfg = config('dps', 'inpainting', [])
        counts = dict(forwards=1000, forward_attempts=1000, input_vjp_attempts=1000,
                      optimizer_backward_attempts=0, optimizer_backward_completed=0, calls=cfg['grid'],
                      input_vjp_calls=1000, input_vjp_completed=999, nested_checkpoint_grad_calls=0,
                      nested_checkpoint_grad_completed=0)
        with self.assertRaisesRegex(ValueError, 'observed VJP'):
            rt.check_budget(cfg, counts)

    def test_checkpoint_nested_grad_does_not_double_count_input_vjp(self):
        x = torch.ones(2, requires_grad=True)
        weight = torch.tensor(.5, requires_grad=True)
        with rt.counted(TinyModel()) as counts:
            output = checkpoint(lambda x: x * weight, (x,), (weight,), True)
            self.assertTrue(torch.equal(torch.autograd.grad(output.sum(), x)[0], torch.full_like(x, .5)))
        self.assertEqual(counts['input_vjp_calls'], counts['input_vjp_completed'])
        self.assertEqual(counts['input_vjp_completed'], 1)
        self.assertEqual(counts['nested_checkpoint_grad_completed'], 1)

    def test_actual_preflight_paths_reject_modified_weight_and_png_bytes(self):
        evidence, files = protocol.evidence, rt.files
        with TemporaryDirectory() as temp:
            workspace = Path(temp)
            a102, a154, images = (workspace / name for name in ('a102', 'a154', 'images'))
            for path in (a102, a154, images):
                path.mkdir()
            weight = workspace / 'ffhq_10m.pt'
            weight.write_bytes(b'CPU checkpoint identity fixture')
            checkpoint_id = dict(path=str(weight), sha256=files.digest(weight))
            motion = a102 / 'motion_kernel.npy'
            np.save(motion, np.eye(61, dtype=np.float32), allow_pickle=False)
            files.write(a102 / 'plan.json', dict(experiment=rt.parent.zaps.rules.EXPERIMENT,
                                                checkpoint=checkpoint_id, cases=[], motion_kernel_sha256=files.digest(motion)))
            for image_id in protocol.IDS:
                Image.new('RGB', (256, 256), (int(image_id), 64, 96)).save(images / f'{image_id}.png')
            prior = a154 / 'holdout_zaps_gaussian_deblur'
            cfg = protocol.historical_prepare()('zaps', 'gaussian_deblur', images, a102)
            cfg.update(experiment='A154', arms=['SCALAR', 'K1', 'K4', 'K12'], depths=[1, 4, 12])
            code_hashes = {name: files.digest(protocol.PROJECTS / 'utils' / name)
                           for name in (evidence.PARENT_SCRIPT, *evidence.PARENT_DEPENDENCIES)}
            metadata = dict(experiment='A154', mode='holdout', host='zaps', task='gaussian_deblur')
            files.write(prior / 'resolved_config.json', dict(metadata, settings=cfg,
                        input_sha256=cfg['source_sha256'], code_sha256=code_hashes))
            files.write(prior / 'summary.json', dict(metadata, status='complete',
                        cases=[dict(status='complete', case=case) for case in cfg['cases']]))
            with patch.object(protocol, 'check_code', return_value={'commit': 'CPU-test'}), \
                    patch.dict(files.CHECKPOINTS, {'ffhq': checkpoint_id}), \
                    patch.object(protocol, 'cpu_operator_gate', return_value=0.), \
                    patch.object(evidence, 'software_environment', return_value=({}, {'metrics_code': str(
                        protocol.PROJECTS / 'utils/metrics.py')})):
                common, cells, _ = protocol.qualify(('zaps',), images, a102, a154)
                self.assertEqual(len(cells), 4)
                self.assertEqual(common['checkpoint'], checkpoint_id)
                weight.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                    protocol.qualify(('zaps',), images, a102, a154)
                (images / '00020.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'frozen FFHQ image changed'):
                    protocol.qualify(('zaps',), images, a102, a154)

    def test_interrupted_pair_resume_gallery_summary_and_corruption_gates(self):
        model = TinyModel()
        wave = OrthogonalDWT2D(wave='db4', level=1)
        truth = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
        metrics = (dict(quality=dict(psnr=20., ssim=.5, lpips=.2), raw_mse=.02),
                   dict(quality=dict(psnr=19., ssim=.7, lpips=.15), raw_mse=.03))
        common = dict(code={'commit': 'test', 'native_parent': protocol.PARENT}, sigma=.05)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / '00020.png'
            Image.new('RGB', (8, 8)).save(path)
            case = make_case('inpainting', image=str(path), image_sha256=rt.files.digest(path))
            cfg = config('zaps', case['task'], [case])
            name = 'zaps_inpainting'
            folder = a160.cell_path(root, name) / 'cases' / case['image_id']
            configs = {name: (cfg, None)}
            pair = a160.pair_id(common, cfg, case)
            with patch.object(rt.parent, 'operator', tiny_operator), patch.object(rt, 'load_truth', return_value=truth):
                with patch.object(rt, 'reconstruct', side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        a160.run_pair(folder, common, cfg, case, None, model, wave, {'uuid': 'CPU'}, None)
                self.assertIsNone(a160.load_pair(folder, cfg, case, pair))
                self.assertEqual(len(list((folder / 'attempts').glob('*/run.json'))), 1)
                with patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics):
                    row = a160.run_pair(folder, common, cfg, case, None, model, wave, {'uuid': 'CPU'}, None)
            self.assertEqual(a160.load_pair(folder, cfg, case, pair), row)
            self.assertEqual(len(list((folder / 'attempts').glob('*/run.json'))), 2)
            marker = a160.files.read(folder / 'completed.json')
            attempt = folder / 'attempts' / marker['attempt']
            for filename in a160.GALLERY:
                with Image.open(attempt / filename) as image:
                    self.assertEqual((image.format, image.size), ('PNG', (8, 8)))
                    image.verify()
            rows, pending = a160.load_completed(root, common, configs)
            self.assertEqual(pending, {name: []})
            with patch.object(rt.panel.admission, 'check') as gpu_check, redirect_stdout(io.StringIO()) as output:
                a160.execute(root, ('zaps',), 0, common, configs, {})
                gpu_check.assert_not_called()
            self.assertIn('A160 partial | validated pairs 1/120', output.getvalue())
            text = (root / 'SUMMARY.txt').read_text()
            self.assertIn('zaps_inpainting | partial 1/10', text)
            self.assertIn('LPIPS BASE=0.200000 OURS=0.150000 Δ=-0.050000 wins=1/1 (100%)', text)
            self.assertIn('PSNR BASE=20.000000 OURS=19.000000 Δ=-1.000000 wins=0/1 (0%)', text)
            self.assertIn('BASE 300F/0VJP/10B, OURS 300F/0VJP/10B', text)
            with (root / 'paired_per_image.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)
            with self.assertRaisesRegex(ValueError, 'incompatible per-pair marker'):
                a160.load_completed(root, dict(common, sigma=.1), configs)
            (attempt / 'GT.png').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                a160.load_completed(root, common, configs)

    def test_partial_and_cumulative_tables_keep_metric_directions_and_clock_definitions(self):
        rows = []
        for image_id, ratio, base, delta in (('00020', 3., 1., 1.), ('00021', 1., 9., -1.)):
            pair = dict(image_id=image_id, gpu='CPU', OURS_over_BASE_seconds=ratio)
            for arm in a160.ARMS:
                pair.update({f'{arm}_seconds': base * (ratio if arm == 'OURS' else 1),
                             f'{arm}_timing_status': 'no_other_pid_sampled', f'{arm}_F': 300,
                             f'{arm}_VJP': 0, f'{arm}_optimizer_B': 10})
                pair.update({f'{arm}_{key}': 0 for key in a160.ACTION_KEYS})
            pair.update({f'delta_{key}': 0 for key in rt.OPERATIONS})
            for metric, sign in (('psnr', 1), ('ssim', 1), ('lpips', -1)):
                pair.update({f'BASE_{metric}': 3., f'OURS_{metric}': 3. + sign * delta,
                             f'delta_{metric}': sign * delta})
            rows.append(pair)
        group = a160.summarize(rows)
        self.assertEqual(group['timing']['pair_ratio_median'], 2.)
        self.assertEqual(group['timing']['arm_means_ratio'], 1.2)
        self.assertEqual(group['metrics']['lpips']['worst_delta'], 1.)
        self.assertTrue(all(item['wins'] == 1 and item['worst_id'] == '00021' for item in group['metrics'].values()))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            common = dict(code={'commit': 'test', 'native_parent': protocol.PARENT})
            all_rows = {name: [dict(rows[0], image_id=image_id) for image_id in protocol.IDS]
                        for name in protocol.CELL_NAMES}
            all_rows['dps_inpainting'] = [dict(rows[1], image_id=image_id) for image_id in protocol.IDS]
            all_rows['zaps_super_resolution'] = [dict(rows[0], image_id=image_id, delta_psnr=.03)
                                                 for image_id in protocol.IDS]
            zaps = {name: pairs for name, pairs in all_rows.items() if name.startswith('zaps_')}
            a160.write_report(root, common, zaps)
            self.assertIn('A160 partial | validated pairs 40/120', (root / 'SUMMARY.txt').read_text())
            self.assertIn('blur_6_cells | incomplete', (root / 'SUMMARY.txt').read_text())
            a160.write_report(root, common, all_rows)
            self.assertIn('A160 complete | validated pairs 120/120', (root / 'SUMMARY.txt').read_text())
            report = a160.files.read(root / 'summary.json')
            self.assertEqual(report['matrix']['all_12_cells']['verdict'], 'negative')
            self.assertEqual(report['matrix']['blur_6_cells']['verdict'], 'positive')
            self.assertEqual(report['matrix']['all_12_cells']['categories']['uncertain'], ['zaps_super_resolution'])
            self.assertEqual(report['matrix']['all_12_cells']['categories']['negative'], ['dps_inpainting'])
            self.assertIn('OURS−BASE cell H/Ht/DWT analysis/DWT synthesis/physical VJP=', (root / 'SUMMARY.txt').read_text())
            self.assertEqual(len((root / 'paired_per_image.csv').read_text().splitlines()), 121)

    def test_entry_refuses_shared_and_a71_writes_and_internal_symlinks(self):
        from utils import diag_shrink_multitask

        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            shared, a71, safe = (directory / name for name in ('shared', 'a71', 'safe'))
            for path in (shared, a71, safe):
                path.mkdir()
            alias = directory / 'alias'
            alias.symlink_to(a71, target_is_directory=True)
            asset = a71 / 'motion_kernel.npy'
            asset.write_bytes(b'keep')
            (safe / 'cells').symlink_to(a71, target_is_directory=True)
            with patch.object(diag_shrink_multitask, 'ROOT', str(a71)), \
                    patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'), patch.object(a160, 'qualify_session') as qualify:
                for target in (shared / 'new', alias / 'new', safe):
                    args = ['a160', '--root', str(target), '--shared-checkout', str(shared), '--gpu', '0']
                    with patch.object(sys, 'argv', args), self.assertRaisesRegex(ValueError, 'overlaps|symlink'):
                        a160.main()
                qualify.assert_not_called()
            self.assertEqual(list(shared.iterdir()), [])
            self.assertEqual(list(a71.iterdir()), [asset])
            self.assertEqual(asset.read_bytes(), b'keep')
            self.assertEqual(list(safe.iterdir()), [safe / 'cells'])

    def test_entry_retains_old_summary_on_qualified_input_overlap_or_lock_failure(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            root = directory / 'results'
            root.mkdir()
            summary = root / 'SUMMARY.txt'
            summary.write_text('old summary\n')
            args = ['a160', '--root', str(root), '--gpu', '0']
            with patch.object(sys, 'argv', args), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'), \
                    patch.object(a160, 'qualify_session', return_value=({}, {}, {})), \
                    patch.object(a160, 'qualified_inputs', return_value=[root / 'kernel.npy']), \
                    redirect_stdout(io.StringIO()) as stdout:
                with self.assertRaisesRegex(ValueError, 'overlaps'):
                    a160.main()
                self.assertFalse((root / '.a160.lock').exists())
                with patch.object(a160, 'qualified_inputs', return_value=[]), a160.exclusive(root / '.a160.lock'):
                    with self.assertRaisesRegex(RuntimeError, 'lock is held'):
                        a160.main()
                self.assertEqual(stdout.getvalue(), '')
            self.assertEqual(summary.read_text(), 'old summary\n')

    def test_hosts_from_separate_batches_are_qualified_together(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            common = dict(experiment='A160', schema=1)
            configs = {name: (dict(host=name.split('_', 1)[0]), None) for name in protocol.CELL_NAMES}
            a160.bind_json(root / 'resolved_config.json', common)
            a160.bind_json(a160.cell_path(root, 'zaps_inpainting') / 'resolved_config.json',
                           configs['zaps_inpainting'][0])
            with patch.object(protocol, 'qualify', return_value=(common, configs, {})) as qualify:
                a160.qualify_session(root, ('dps',), root, root, root)
                qualify.assert_called_once_with(('zaps', 'dps'), root, root, root)
            with patch.object(protocol, 'qualify', return_value=(dict(common, schema=2), configs, {})):
                with self.assertRaisesRegex(ValueError, 'root code, input, software or protocol changed'):
                    a160.qualify_session(root, ('dps',), root, root, root)
        self.assertEqual(a160.requested_hosts('zaps,pigdm,dps'), rt.HOSTS)

    def test_super_resolution_pairing_across_all_hosts_and_zaps_sr_prefix_sync(self):
        model = TinyModel()
        wave = OrthogonalDWT2D(wave='db4', level=1)
        truth = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
        metrics = (dict(quality=dict(psnr=20., ssim=.5, lpips=.2), raw_mse=.02),
                   dict(quality=dict(psnr=21., ssim=.6, lpips=.18), raw_mse=.018))
        common = dict(code={'commit': 'test', 'native_parent': protocol.PARENT}, sigma=.05)
        pigdm = rt.native_adapter('pigdm', 'super_resolution')
        schedule = protocol.cpu_pigdm_schedule()
        with TemporaryDirectory() as temp, rt.native.dps_reference_scope(), \
                patch.object(rt.parent, 'operator', tiny_operator), \
                patch.object(rt, 'load_truth', return_value=truth), \
                patch.object(pigdm, 'original_diffusion', return_value=schedule), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            path = root / '00020.png'
            Image.new('RGB', (8, 8)).save(path)
            sha = rt.files.digest(path)

            # 1) All three hosts pass run_pair + validate_pair on super_resolution.
            for host in rt.HOSTS:
                with self.subTest(host=host, mode='clean_sr_pair'):
                    case = make_case('super_resolution', image=str(path), image_sha256=sha)
                    cfg = config(host, 'super_resolution', [case])
                    folder = a160.cell_path(root, f'{host}_super_resolution') / 'cases' / case['image_id']
                    with patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics):
                        row = a160.run_pair(folder, common, cfg, case, None, model, wave, {'uuid': 'CPU'}, None)
                    self.assertEqual(row['arms']['BASE']['pairing'], row['arms']['OURS']['pairing'])
                    if host == 'zaps':
                        self.assertFalse(row['prefix_sync']['synced'])
                    else:
                        self.assertNotIn('prefix_sync', row)

            # 2) Simulate CUDA atomicAdd float32 drift in ZAPS SR epochs 1-9 on odd image 00021:
            #    BASE must still run first and remain unmodified; only OURS consumes BASE's anchor.
            original_snapshot = rt.clock.snapshot
            def make_drifted_snapshot(delta):
                calls = [0]
                def drifted(zaps_obj, init_noise):
                    calls[0] += 1
                    if calls[0] == 2:
                        with torch.no_grad():
                            zaps_obj.zeta.add_(delta)
                            zaps_obj.D.add_(delta)
                    return original_snapshot(zaps_obj, init_noise)
                return drifted

            path_odd = root / '00021.png'
            Image.new('RGB', (8, 8)).save(path_odd)
            sha_odd = rt.files.digest(path_odd)
            case_sr_odd = make_case('super_resolution', image_id='00021', image=str(path_odd), image_sha256=sha_odd)
            cfg_sr_odd = config('zaps', 'super_resolution', [case_sr_odd])
            folder_sync = a160.cell_path(root, 'zaps_super_resolution_sync') / 'cases' / case_sr_odd['image_id']
            arm_order = []
            original_reconstruct = rt.reconstruct
            def tracking_reconstruct(cfg_arg, case_arg, arm_arg, *args, **kwargs):
                arm_order.append(arm_arg)
                return original_reconstruct(cfg_arg, case_arg, arm_arg, *args, **kwargs)

            with patch.object(rt, 'reconstruct', side_effect=tracking_reconstruct), \
                    patch.object(rt.clock, 'snapshot', side_effect=make_drifted_snapshot(1e-5)), \
                    patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics):
                row_sync = a160.run_pair(folder_sync, common, cfg_sr_odd, case_sr_odd, None, model, wave, {'uuid': 'CPU'}, None)
            self.assertEqual(arm_order, ['BASE', 'OURS'])
            self.assertEqual(row_sync['arms']['BASE']['pairing'], row_sync['arms']['OURS']['pairing'])
            self.assertEqual(row_sync['prefix_sync']['source_arm'], 'BASE')
            self.assertEqual(row_sync['prefix_sync']['target_arm'], 'OURS')
            self.assertTrue(row_sync['prefix_sync']['synced'])
            self.assertGreater(row_sync['prefix_sync']['zeta_max_abs'], 0.)
            self.assertGreater(row_sync['prefix_sync']['D_max_abs'], 0.)

            # Verify BASE output on odd image 00021 matches unmodified direct_native exactly.
            op_sr = tiny_operator('zaps', case_sr_odd, 'cpu', None)
            y_sr = rt.observe(op_sr, truth, case_sr_odd)
            with rt.counted(model) as base_count:
                direct_out = direct_native(cfg_sr_odd, case_sr_odd, model, op_sr, y_sr, base_count)
            anchor_check = {}
            with rt.counted(model) as base_count2:
                base_out, base_pairing, _ = rt.reconstruct(cfg_sr_odd, case_sr_odd, 'BASE', model, wave, y_sr, None,
                                                           None, base_count2, prefix_anchor=anchor_check)
            self.assertTrue(torch.equal(direct_out, base_out))
            self.assertEqual(base_pairing, row_sync['arms']['BASE']['pairing'])

            # Defensive guard: passing a populated anchor to BASE must hard-fail.
            with rt.counted(model) as guard_count, \
                    self.assertRaisesRegex(ValueError, 'native BASE must never consume a prefix sync anchor'):
                rt.reconstruct(cfg_sr_odd, case_sr_odd, 'BASE', model, wave, y_sr, None, None, guard_count,
                               prefix_anchor=anchor_check)

            # 3) Excessive drift on ZAPS SR still hard-fails.
            case_sr = make_case('super_resolution', image=str(path), image_sha256=sha)
            cfg_sr = config('zaps', 'super_resolution', [case_sr])
            folder_bad = a160.cell_path(root, 'zaps_super_resolution_bad') / 'cases' / case_sr['image_id']
            with patch.object(rt.clock, 'snapshot', side_effect=make_drifted_snapshot(0.2)), \
                    patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics), \
                    self.assertRaisesRegex(ValueError, 'prefix drift too large'):
                a160.run_pair(folder_bad, common, cfg_sr, case_sr, None, model, wave, {'uuid': 'CPU'}, None)

            # 4) Non-SR ZAPS tasks keep parity alternation (odd image 00021 runs OURS first) and never sync.
            case_blur_odd = make_case('gaussian_deblur', image_id='00021', image=str(path_odd), image_sha256=sha_odd)
            cfg_blur_odd = config('zaps', 'gaussian_deblur', [case_blur_odd])
            folder_blur = a160.cell_path(root, 'zaps_gaussian_deblur') / 'cases' / case_blur_odd['image_id']
            blur_order = []
            def tracking_blur(cfg_arg, case_arg, arm_arg, *args, **kwargs):
                blur_order.append(arm_arg)
                return original_reconstruct(cfg_arg, case_arg, arm_arg, *args, **kwargs)
            with patch.object(rt, 'reconstruct', side_effect=tracking_blur), \
                    patch.object(rt.clock, 'snapshot', side_effect=make_drifted_snapshot(1e-5)), \
                    patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics), \
                    self.assertRaisesRegex(ValueError, 'observation, initial state, or RNG differs'):
                a160.run_pair(folder_blur, common, cfg_blur_odd, case_blur_odd, None, model, wave, {'uuid': 'CPU'}, None)
            self.assertEqual(blur_order, ['OURS', 'BASE'])

    def test_compatible_prior_commit_resume_reuses_completed_zaps_cells_only(self):
        from modules.diffusion_model import FFHQDiffusionModel

        model = TinyModel()
        wave = OrthogonalDWT2D(wave='db4', level=1)
        truth = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
        metrics = (dict(quality=dict(psnr=20., ssim=.5, lpips=.2), raw_mse=.02),
                   dict(quality=dict(psnr=21., ssim=.6, lpips=.15), raw_mse=.018))
        prior_code = dict(
            commit='56392d1fbc45384917d6e43d66eb5aabd0011d5b',
            tree='234fe02d7007809a7f1f2a5828c37e77a74959c3',
            native_parent=protocol.PARENT,
        )
        # Exact 14-key resolved_config.json schema written by 56392d1fbc45384917d6e43d66eb5aabd0011d5b.
        common_prior = dict(
            experiment='A160',
            schema=2,
            code=prior_code,
            checkpoint=dict(path='/data0/ffhq_10m.pt', sha256='a' * 64),
            model_config=FFHQDiffusionModel.MODEL_CONFIG,
            reference=dict(resolved_config=dict(path='/a154/resolved_config.json', sha256='b' * 64),
                           parent_code_record={}, compatible_parent_commits=[protocol.PARENT],
                           summary=dict(path='/a154/summary.json', sha256='c' * 64)),
            images={'00020': 'd' * 64},
            sigma=.05,
            size=256,
            software=dict(python='3.10.14', platform='Linux-x86_64', packages={'torch': '2.1.0'},
                          torch_threads=[8, 8], numerical_env={'MKL_THREADING_LAYER': 'GNU', 'OMP_NUM_THREADS': None},
                          torch_build_sha256='e' * 64, guided_diffusion={'script_util.py': 'f' * 64},
                          metrics_code_sha256='1' * 64, lpips_sha256={'alexnet_backbone': '2' * 64},
                          effective_lpips_weights={'net.0.weight': '3' * 64}),
            precision='LEGACY_IEEE',
            arms=list(rt.ARMS),
            method='original_noise_shrink_native_scalar_A118_physical_K1',
            representatives=list(protocol.REPRESENTATIVES),
        )
        common_new = dict(common_prior, code=dict(commit='new-fix-commit', tree='new-fix-tree',
                                                  native_parent=protocol.PARENT))
        with TemporaryDirectory() as temp, patch.object(rt.parent, 'operator', tiny_operator), \
                patch.object(rt, 'load_truth', return_value=truth), redirect_stdout(io.StringIO()):
            root = Path(temp)
            path = root / '00020.png'
            Image.new('RGB', (8, 8)).save(path)
            sha = rt.files.digest(path)
            case_inp = make_case('inpainting', image=str(path), image_sha256=sha)
            cfg_inp = config('zaps', 'inpainting', [case_inp])
            configs = {'zaps_inpainting': (cfg_inp, None)}
            a160.bind_json(root / 'resolved_config.json', common_prior)
            a160.bind_json(a160.cell_path(root, 'zaps_inpainting') / 'resolved_config.json', cfg_inp)
            folder_inp = a160.cell_path(root, 'zaps_inpainting') / 'cases' / case_inp['image_id']
            with patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics):
                a160.run_pair(folder_inp, common_prior, cfg_inp, case_inp, None, model, wave, {'uuid': 'CPU'}, None)

            # Upgrading to the new commit reuses the completed zaps_inpainting pair without GPU work.
            a160.validate_session(root, common_new, configs)
            # Even if a future common adds an extra key, projection still matches the 56392d1f schema.
            a160.validate_session(root, dict(common_new, extra_future_key='v2'), configs)
            rows, pending, reused = a160.load_completed(root, common_new, configs, track_reused=True)
            self.assertEqual(pending, {'zaps_inpainting': []})
            self.assertEqual(len(rows['zaps_inpainting']), 1)
            self.assertEqual(reused, {'zaps_inpainting': 1})
            with patch.object(rt.panel.admission, 'check') as gpu_check, redirect_stdout(io.StringIO()) as out:
                a160.execute(root, ('zaps',), 0, common_new, configs, {})
                gpu_check.assert_not_called()
            self.assertIn('Reused compatible prior-commit (56392d1f) pairs: 1 (zaps_inpainting=1).', out.getvalue())
            self.assertIn('Order note: zaps_super_resolution runs fixed BASE-first', out.getvalue())
            summary_json = a160.files.read(root / 'summary.json')
            self.assertEqual(summary_json['reused_prior_pairs'], {'zaps_inpainting': 1})
            self.assertIn('fixed BASE-first', summary_json['zaps_sr_arm_order'])

            # Prior-commit zaps_super_resolution pairs are NOT accepted for reuse.
            case_sr = make_case('super_resolution', image=str(path), image_sha256=sha)
            cfg_sr = config('zaps', 'super_resolution', [case_sr])
            folder_sr = a160.cell_path(root, 'zaps_super_resolution') / 'cases' / case_sr['image_id']
            with patch.object(rt.a154.bridge, 'output_metrics', side_effect=metrics):
                a160.run_pair(folder_sr, common_prior, cfg_sr, case_sr, None, model, wave, {'uuid': 'CPU'}, None)
            with self.assertRaisesRegex(ValueError, 'incompatible per-pair marker'):
                a160.load_completed(root, common_new, {'zaps_super_resolution': (cfg_sr, None)})

            # Mismatches report the exact differing key path(s) in the error message.
            with self.assertRaisesRegex(ValueError, r'root code, input, software or protocol changed.*sigma'):
                a160.validate_session(root, dict(common_new, sigma=.1), configs)
            changed_sw = dict(common_new, software=dict(common_new['software'], torch_threads=[4, 4]))
            with self.assertRaisesRegex(ValueError, r'software\.torch_threads'):
                a160.validate_session(root, changed_sw, configs)


if __name__ == '__main__':
    unittest.main()
