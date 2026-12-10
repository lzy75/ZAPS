"""Exercise the A162 shell entry and publisher against isolated Git fixtures."""
import shutil
import unittest

from utils import test_a161_scalar_anchor_delivery as shared


class DeliveryTests(unittest.TestCase):
    git = shared.DeliveryTests.git
    invoke = shared.DeliveryTests.invoke
    assert_success = shared.DeliveryTests.assert_success
    setUp = shared.DeliveryTests.setUp

    def test_archive_whitelist_http_fallback_and_append_only(self):
        run = shared.DeliveryTests.fixture_run(self)
        pngs = {f'representative/imagenet_{task}_00000_{arm}.png'
                for task in ('super_resolution', 'motion_deblur') for arm in ('scalar','K1','subband')}
        for filename in pngs:
            path = run/filename
            if path.is_symlink():
                path.unlink()
            path.write_bytes(filename.encode())
        (run/'representative/imagenet_motion_deblur_00001_subband.png').write_bytes(b'other image')
        (run/'run.log').write_text('unsynced log')
        flags = dict(FAIL_TRANSPORT='22,443', EXPECTED_TIMEOUT='180', INJECT_RACE='1')
        sync = shared.REPO/'projects/utils/sync_a161_scalar_anchor.sh'
        result = self.invoke(sync, run, 'anchored-subband', **flags)
        self.assert_success(result)
        self.assertIn('rejected', result.stderr)
        self.assertIn('push https', self.trace.read_text())
        prefix = f'synced_results/diag_a162_anchored_subband/{run.name}'
        expected = {'summary.json', 'SUMMARY.txt', 'paired_per_image.csv', *pngs}
        remote_files = self.git('-C', self.remote, 'ls-tree', '-r', '--name-only', shared.RESULTS).splitlines()
        self.assertEqual(set(remote_files), {'kept.txt', *(f'{prefix}/{name}' for name in expected)})
        self.assert_success(self.invoke(sync, run, 'anchored-subband', **flags))
        (run/'summary.json').write_text('{}')
        self.assertEqual(self.invoke(sync, run, 'anchored-subband', **flags).returncode, 65)
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')

    def test_launcher_retains_run_status_and_preflight_failure_blocks_assignment(self):
        checkout = self.root/'launcher'
        (checkout/'projects/utils').mkdir(parents=True)
        for path in ('projects/run_a162_anchored_subband.sh', 'projects/utils/sync_a161_scalar_anchor.sh'):
            shutil.copyfile(shared.REPO/path, checkout/path)
        self.git('init', '-q', checkout)
        self.git('-C', checkout, '-c', 'user.name=Fixture', '-c', 'user.email=f@example.com',
                 'commit', '-qm', 'test', '--allow-empty')
        pin = self.git('-C', checkout, 'rev-parse', 'HEAD')
        python = self.root/'fake-python'
        python.write_text('#!/usr/bin/env bash\n[[ $3 == anchored-subband && ${10} == imagenet-sr-motion ]] || exit 99\n'
                          'printf "%s=%s\\n" "$4" "$CUDA_VISIBLE_DEVICES"\n'
                          'if [[ $4 == preflight ]]; then exit "${EXIT_PREFLIGHT:-0}"; fi\n'
                          'printf "Native fixture summary\\n" > "$6/SUMMARY.txt"\n'
                          'printf "{}\\n" > "$6/summary.json"\nexit "${EXIT_RUN:-0}"\n')
        python.chmod(0o755)
        launcher = checkout/'projects/run_a162_anchored_subband.sh'
        for label, preflight, run, code in (('cpuFail','17','0',17), ('targetFail','0','42',42), ('syncFail','0','0',0)):
            with self.subTest(label=label):
                location = self.root/f'20261210T121200Z-{label}'
                location.mkdir()
                call = self.invoke(launcher, location, pin, A162_GPU='1', A161_ANCHOR_PYTHON=str(python),
                                   FAIL_TRANSPORT='22,443,https', EXPECTED_TIMEOUT='180',
                                   EXIT_PREFLIGHT=preflight, EXIT_RUN=run)
                self.assertEqual(call.returncode, code, msg=call.stdout+call.stderr)
                self.assertIn('preflight=\n', call.stdout)
                self.assertEqual('run=1\n' in call.stdout, preflight == '0')
                self.assertIn('WARNING A162 result push failed', call.stderr)
                self.assertTrue((location/'SUMMARY.txt').is_file())
