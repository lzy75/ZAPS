"""CPU regression using the actual native sampler loops and frozen A160 ledger."""
from contextlib import redirect_stderr
import csv
import io
from pathlib import Path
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
                        for arm in a160.ARMS:
                            with rt.counted(model) as count:
                                arms[arm] = rt.reconstruct(cfg, case, arm, model, wave, y, mask, psf, count)
                            self.assertEqual((count['forwards'], count['input_vjp_completed'],
                                              count['optimizer_backward_completed']), rt.BUDGETS[host])
                            physical = (len(cfg['positions']) if arm == 'OURS' and host != 'pigdm' and
                                        task == 'super_resolution' else 0)
                            self.assertEqual(count['physical_Ht_vjp_completed'], physical)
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
            with patch.object(rt.panel.admission, 'check') as gpu_check:
                a160.execute(root, ('zaps',), 0, common, configs, {})
                gpu_check.assert_not_called()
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
            all_rows = {name: [dict(rows[i % 2], image_id=image_id) for i, image_id in enumerate(protocol.IDS)]
                        for name in protocol.CELL_NAMES}
            zaps = {name: pairs for name, pairs in all_rows.items() if name.startswith('zaps_')}
            a160.write_report(root, common, zaps)
            self.assertIn('A160 partial | validated pairs 40/120', (root / 'SUMMARY.txt').read_text())
            a160.write_report(root, common, all_rows)
            self.assertIn('A160 complete | validated pairs 120/120', (root / 'SUMMARY.txt').read_text())
            self.assertEqual(len((root / 'paired_per_image.csv').read_text().splitlines()), 121)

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


if __name__ == '__main__':
    unittest.main()
