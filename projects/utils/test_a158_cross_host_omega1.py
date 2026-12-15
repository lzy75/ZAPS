"""CPU-only gates for the frozen archive schemas, native sampler bindings and pairing."""
import copy
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import yaml

from modules.wavelet import OrthogonalDWT2D
from utils import diag_a158_cross_host_omega1 as a158
from utils.test_dps_multiplier_transfer_runtime import Network


class A158Tests(unittest.TestCase):
    def test_frozen_config_and_input_gates(self):
        files = a158.files
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for image_id in a158.a152.IDS:
                Image.new('RGB', (256, 256), (int(image_id), 0, 0)).save(root / f'{image_id}.png')
            motion = root / 'motion_kernel.npy'
            np.save(motion, np.eye(61, dtype=np.float32))
            for host, task in a158.CELLS:
                with self.subTest(host=host, task=task):
                    grid, active, _ = a158.panel.schedule(host)
                    cases = [dict(image_id=image_id, image=str(root / f'{image_id}.png'),
                                  image_sha256=files.digest(root / f'{image_id}.png'), sigma=.05, task=task,
                                  key=f'{task}_{image_id}_n050_s{1000+int(image_id)}', seed=1000+int(image_id),
                                  measurement_seed=(1000 if host == 'dps' else 2000)+int(image_id),
                                  kernel_seed=3000+int(image_id), mask_seed=2001000+int(image_id))
                             for image_id in a158.a152.IDS]
                    cfg = dict(host=host, task=task, grid=grid, positions=list(active), cases=cases,
                               kernel=str(motion) if task == 'motion_deblur' else None,
                               checkpoint={'sha256': 'a'*64}, source_sha256={})
                    tag = 'A152' if host == 'dps' else 'A154'
                    if host == 'dps':
                        cfg.update(experiment=tag, candidate='K4', caps=a158.a152.DEPTHS, arms=list(a158.a152.ARMS),
                                   solver_rtol=.01, code_sha256={'/current/native.py': 'b'*64})
                        archive = dict(cfg, code_sha256={'/prior/native.py': 'b'*64})
                        folder = root / tag / task
                        preparer, method = a158.a152, 'prepare'
                    else:
                        cfg.update(experiment=tag, arms=['SCALAR', *(f'K{k}' for k in a158.a154.HOLDOUT[host, task])])
                        ev = a158.evidence
                        manifest = {ev.PARENT_SCRIPT: ev.PARENT_SCRIPT_SHA[ev.PARENT]}
                        manifest.update({name: files.digest(ev.PROJECTS / 'utils' / name)
                                         for name in ev.PARENT_DEPENDENCIES})
                        archive = dict(experiment=tag, mode='holdout', host=host, task=task,
                                       settings=cfg, input_sha256={}, code_sha256=manifest)
                        folder = root / tag / f'holdout_pigdm_{task}'
                        preparer, method = a158.a154, 'holdout_inputs'
                    configs = dict(a158.SOURCES, a152=root / 'A152', a154=root / 'A154')
                    files.write(folder / 'resolved_config.json', archive)
                    expected_cost = len(grid)*len(cfg['arms'])
                    cost = dict(forward_attempts=expected_cost, forwards=expected_cost,
                                input_vjp_attempts=expected_cost, optimizer_backward_attempts=0, input_jvp_attempts=0)
                    records = []
                    fixture = root / 'fixture.pt'
                    torch.save(dict(y=torch.zeros(1, 3, 256, 256), mask=None), fixture)
                    payload = fixture.read_bytes()
                    for case in cases:
                        path = folder / 'cases' / case['key'] / 'observation.pt'
                        row = dict(status='complete', case=case, arms={arm: {} for arm in cfg['arms']},
                                   artifacts={'observation.pt': files.digest(fixture)})
                        row['actual_cost' if host == 'dps' else 'cost'] = cost
                        files.write(path.with_name('run.json'), row)
                        path.write_bytes(payload)
                        records.append(row)
                    files.write(folder / 'summary.json', dict(experiment=tag, status='complete', task=task,
                                host=host, mode='holdout', cases=records, group={'images': len(cases)}))
                    with patch.object(preparer, method, return_value=cfg):
                        out = root / 'copy' / a158.cell_name(host, task)
                        prepared, kernel, references = a158.preflight_cell(host, task, configs, root, out)
                        self.assertEqual(prepared, cfg)
                        self.assertEqual(kernel is None, task == 'gaussian_deblur')
                        self.assertEqual(len(references['observations']), 10)
                        case = cases[0]
                        obs = references['observations'][case['key']]
                        self.assertEqual(obs['file']['sha256'], obs['copy']['sha256'])
                        self.assertEqual(obs['tensor']['shape'], [1, 3, 256, 256])
                        Path(obs['file']['path']).write_bytes(b'changed')
                        with self.assertRaisesRegex(ValueError, 'observation SHA-256'):
                            a158.observation_record(folder / 'cases' / case['key'], case, records[0], cfg)
                    changed = copy.deepcopy(cfg)
                    changed['cases'][0]['measurement_seed'] += 1
                    bad_archive = copy.deepcopy(archive)
                    if host == 'pigdm':
                        bad_archive['settings'] = changed
                    else:
                        bad_archive = changed
                    with self.assertRaisesRegex(ValueError, 'seeds differ'):
                        a158.config_gate(host, task, changed, bad_archive)

    def test_actual_native_omega_one_and_k1(self):
        dps_root = Path(__file__).resolve().parents[2] / 'DPS'
        config = yaml.safe_load((dps_root / 'configs/diffusion_config.yaml').read_text())
        config['timestep_respacing'] = '8'
        wave = OrthogonalDWT2D(wave='db4', level=1)
        kernel = np.array([[0., .1, 0.], [.25, .3, .1], [0., .25, 0.]], dtype=np.float32)
        with a158.native.dps_reference_scope():
            for host, task in a158.CELLS:
                with self.subTest(host=host, task=task):
                    grid = ([(999*index + 3)//7 for index in range(7, -1, -1)] if host == 'dps'
                            else list(range(875, -1, -125)))
                    cfg = dict(host=host, positions=grid[-2:], grid=grid, diffusion_config=config, dps_root=dps_root)
                    net = Network()
                    model = SimpleNamespace(model=net, device='cpu')
                    case = dict(task=task, sigma=.05, seed=1020)
                    # Tiny linear operators keep this check independent of FFHQ inputs and GPU.
                    if host == 'pigdm':
                        runtime = a158.history.native({'case': case}, host)
                        op = runtime.Operator(task, 'cpu', size=8, kernel=kernel)
                        # The vendored schedule constructor hardcodes two device transfers.
                        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
                            diffusion = runtime.original_diffusion()
                        schedule = patch.object(runtime, 'original_diffusion', return_value=diffusion)
                    else:
                        weights = torch.linspace(.3, .9, 64).reshape(1, 1, 8, 8)
                        op = SimpleNamespace(H=lambda x: weights*x, transpose=lambda x: weights*x)
                        schedule = nullcontext()
                    y = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
                    identities, outputs = [], []
                    with schedule:
                        for arm in a158.ARMS:
                            with a158.clock.counters(net) as counts:
                                a158.native.initialize_counts(counts)
                                kwargs = {'test_steps': 8} if host == 'pigdm' else {}
                                out, detail, physical = a158.run_native(
                                    cfg, case, arm, model, wave, y, op, counts, size=8, **kwargs)
                                identities.append(a158.history.fingerprint(detail, a158.shared.rng(), counts, host))
                            outputs.append(out)
                            self.assertTrue(all(row['weight'] == row['omega'] == 1. for row in detail['trace']))
                            resolved = [row for row in detail['trace'] if row['resolved']]
                            self.assertTrue(any(row['gamma'] > 0 for row in resolved))
                            for row in resolved:
                                self.assertEqual(row['gamma'], max(0., row['residual_response_dot']) / row['response_energy'])
                            if arm == 'K1':
                                self.assertEqual(len(physical), 2)
                                self.assertTrue(all(row['omega'] == 1. and row['updates'] == 1 for row in physical))
                            else:
                                self.assertEqual(physical, [])
                    self.assertEqual(identities[0], identities[1])
                    self.assertFalse(torch.equal(*outputs))

    def test_paired_summary_and_failed_cell_output(self):
        def arm(psnr, ssim, lpips, seconds, status, updates):
            return dict(quality=dict(psnr=psnr, ssim=ssim, lpips=lpips), raw_mse=.01,
                        full_seconds=seconds, timing_status=status, physical_updates=updates)

        rows = []
        for image_id, delta, delay, timing in (('00020', 1., 2., 'no_other_pid_sampled'),
                                               ('00021', -1., 6., 'shared'), ('00022', 0., 4., 'unknown')):
            case = dict(case=dict(image_id=image_id), arms=dict(
                SCALAR=arm(25., .5, .5, 2., 'no_other_pid_sampled', 0),
                K1=arm(25.+delta, .5+delta/8, .5-delta/8, delay, timing, 1)))
            rows.append(a158.paired_row('dps', 'motion_deblur', case))
        group = a158.summarize(rows)
        self.assertEqual(group['clock'], dict(median=2., no_other_pid_pairs=1, no_other_pid_median=1.))
        for effect in group['effects'].values():
            self.assertEqual((effect['mean'], effect['wins'], effect['ties'], effect['worst_id']), (0., 1, 1, '00021'))
        self.assertGreater(group['effects']['lpips']['worst'], 0.)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = dict(status='failed', stage='test', error='simulated', gpu=2, wall_seconds=1.,
                          paired_cost=6000, cells={'dps_motion_deblur': dict(
                              status='failed', completed_pairs=3, group=group)})
            a158.write_summary(root, report, rows)
            self.assertIn('complete pairs=3/40', (root / 'SUMMARY.txt').read_text())
            self.assertIn('failure: simulated', (root / 'SUMMARY.txt').read_text())
            self.assertEqual(len((root / 'paired_per_image.csv').read_text().splitlines()), 4)


if __name__ == '__main__':
    unittest.main()
