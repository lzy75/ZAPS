"""Local CPU tests for the A172 pairing, damping, and archive transport."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from modules.wavelet import OrthogonalDWT2D
from modules.zaps_algorithm import ZAPS
from utils import diag_a172_holdout_pigdm as a172
from utils import test_a160_multimodel_multitask_main as a160
from utils import test_a161_imagenet as a161
from utils import test_a161_scalar_anchor_delivery as delivery


class SamplerTests(TestCase):
    def test_zaps_shared_prefix_and_all_four_native_operator_paths(self):
        model = a161.SyntheticScore()
        model.sqrt_alphas_cumprod = model.alphas_cumprod.sqrt()
        model.sqrt_one_minus_alphas_cumprod = (1 - model.alphas_cumprod).sqrt()
        truth = torch.linspace(-.4, .4, 3 * 32 * 32).reshape(1, 3, 32, 32)
        scores = dict(psnr=20., ssim=.5, lpips=.2, raw_mse=.1)
        build = a172.rt.parent.operator
        init = a172.ZAPSCase.__init__

        def small_setup(adapter, case):
            init(adapter, case)
            adapter.sampler['img_size'] = 32

        def small_ffhq_operator(host, case, device, kernel):
            if host == 'zaps':
                return a172.p0.runtime.make_operator(case, device, size=32, kernel=kernel)
            return build(host, case, device, kernel)

        with TemporaryDirectory() as tmp, patch.object(a172.ZAPSCase, '__init__', small_setup), \
                patch.object(a172.rt.parent, 'operator', small_ffhq_operator), \
                patch.object(a172.p0, 'metrics', return_value=scores):
            for dataset, image_id in (('ffhq', '00030'), ('imagenet', '00010')):
                for task in a172.TASKS:
                    with self.subTest(dataset=dataset, task=task):
                        case = a160.make_case(task, image_id, dataset=dataset, host='zaps',
                                              study='A172a', representative=True)
                        root = Path(tmp)
                        folder = root / dataset / task
                        folder.mkdir(parents=True)
                        row = a172.zaps_case(root, folder, case, truth, model)
                        self.assertEqual(set(row['arms']), set(a172.ARMS['zaps']))
                        self.assertEqual(row['counts']['prefix']['forwards'], 270)
                        self.assertTrue(all(row['counts'][arm]['forwards'] == 30 for arm in row['arms']))
                        self.assertEqual(row['status'], 'complete')
                        self.assertEqual(len(list((root / 'representative').glob(f'{case["key"]}_*.png'))), 5)
                        saved = torch.load(folder / 'observation.pt', weights_only=True)
                        adapter = a172.ZAPSCase(case)
                        op = adapter.operator(case, 'cpu', saved['mask'], size=32)
                        a160.set_seed(case['seed'])
                        native = ZAPS(model, op, **adapter.sampler)
                        native.optimize(saved['y'], verbose=False)
                        replay = torch.load(folder / 'BASE.pt', weights_only=True)
                        self.assertTrue(torch.equal(native._last_opt_x0, replay))

    def test_pigdm_release_ledger_and_observation_identity(self):
        rt = a172.rt
        model, wave = a160.TinyModel(), OrthogonalDWT2D(wave='db4', level=1)
        truth = torch.linspace(-.17, .13, 192).reshape(1, 3, 8, 8)
        schedule = a160.protocol.cpu_pigdm_schedule()
        for task in a172.TASKS:
            with self.subTest(task=task), TemporaryDirectory() as tmp, \
                    patch.object(rt.parent, 'operator', a160.tiny_operator), \
                    patch.object(rt.native_adapter('pigdm', task), 'original_diffusion', return_value=schedule):
                case = a160.make_case(task)
                cfg = a160.config('pigdm', task, [case])
                op = a160.tiny_operator('pigdm', case, 'cpu', None)
                expected = rt.evidence.tensor_id(rt.observe(op, truth, case))['sha256']
                with self.assertRaisesRegex(ValueError, 'A160 observation hash differs'):
                    a172.a160_observation(Path(tmp), case, op, truth, '0' * 64)
                payload, _ = a172.a160_observation(Path(tmp), case, op, truth, expected)
                result = []
                for arm, beta in (('BASE', 1.), ('OURS', 1.), ('OURS', .5)):
                    with rt.counted(model) as counts:
                        out, fingerprint, trace = rt.reconstruct(
                            cfg, case, arm, model, wave, payload['y'], rt.masked_identity(payload['mask']),
                            None, counts, relaxation=beta)
                    self.assertEqual([step['t'] for step in trace], cfg['positions'] if arm == 'OURS' else [])
                    self.assertEqual((counts['forwards'], counts['input_vjp_completed']), (100, 100))
                    self.assertEqual(counts['selector_steps'], 100 if arm == 'OURS' else 0)
                    result.append((out, fingerprint))
                self.assertEqual(result[0][1], result[1][1])
                self.assertEqual(result[1][1], result[2][1])
                self.assertFalse(torch.equal(result[1][0], result[2][0]))


class SyncTests(TestCase):
    git = delivery.DeliveryTests.git
    invoke = delivery.DeliveryTests.invoke
    assert_success = delivery.DeliveryTests.assert_success
    setUp = delivery.DeliveryTests.setUp

    def test_preferred_transport_and_whitelist(self):
        run = self.root / '20261215T010203Z-a172Test'
        (run / 'representative').mkdir(parents=True)
        expected = {'SUMMARY.txt', 'paired_per_image.csv'}
        for group, ids in a172.IDS.items():
            for task in a172.TASKS:
                for arm in ('GT', 'OBS', *a172.ARMS[group.split('_')[-1]]):
                    expected.add(f'representative/{group}_{task}_{ids.start:05d}_{arm}.png')
        for filename in expected | {'run.log', 'observation.pt'}:
            (run / filename).write_text(filename)
        (run / 'SUMMARY.txt').write_text(f'A172 | complete | 60/60 cases | pin={"a" * 40}\n')
        sync = delivery.REPO / 'projects/utils/sync_a161_scalar_anchor.sh'
        result = self.invoke(sync, run, 'a172', FAIL_TRANSPORT='443,22', EXPECTED_TIMEOUT='180')
        self.assert_success(result)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 443', 'fetch 22', 'fetch https', 'push https'])
        prefix = f'synced_results/diag_a172_holdout_pigdm/{run.name}'
        actual = self.git('-C', self.remote, 'ls-tree', '-r', '--name-only', delivery.RESULTS)
        self.assertEqual(set(actual.splitlines()), {'kept.txt', *(f'{prefix}/{name}' for name in expected)})

    def test_launcher_passes_physical_gpu_and_prints_summary(self):
        launch = Path('projects/run_a172_holdout_pigdm.sh')
        runner = self.source / launch
        runner.parent.mkdir(exist_ok=True)
        shutil.copyfile(delivery.REPO / launch, runner)
        sync = runner.parent / 'utils/sync_a161_scalar_anchor.sh'
        sync.parent.mkdir(exist_ok=True)
        sync.write_text('[[ $2 == a172 && -s $1/SUMMARY.txt ]] && echo synced\n')
        self.git('-C', self.source, 'add', str(launch), str(sync.relative_to(self.source)))
        self.git('-C', self.source, 'commit', '-qm', 'A172 fixture')
        pin = self.git('-C', self.source, 'rev-parse', 'HEAD').strip()
        python = self.root / 'python-stub'
        python.write_text(
            '#!/usr/bin/env bash\n'
            '[[ $8 == "$CUDA_VISIBLE_DEVICES" ]] || exit 68\n'
            'echo "python_gpu=$CUDA_VISIBLE_DEVICES"\n'
            'printf "A172 | complete | 60/60 cases | pin=%s\\n" "$6" > "$4/SUMMARY.txt"\n'
        )
        python.chmod(0o755)
        self.env.pop('A172_GPU', None)
        for device in (None, '4'):
            extra = {'A172_GPU': device} if device else {}
            result = self.invoke(runner, pin, A172_OUTPUT=str(self.root / 'output'),
                                 A172_PYTHON=str(python), **extra)
            self.assert_success(result)
            self.assertIn(f'python_gpu={device or "1"}\n', result.stdout)
            self.assertIn(f'A172 | complete | 60/60 cases | pin={pin}\n', result.stdout)
            self.assertIn('synced\n', result.stdout)
