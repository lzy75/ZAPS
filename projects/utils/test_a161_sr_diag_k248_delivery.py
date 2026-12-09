"""Run the depth bootstrap, launcher and publisher against isolated fixtures."""
import json
from pathlib import Path
import shutil
import unittest

from utils import test_a161_scalar_anchor_delivery as shared

REPO = Path(__file__).resolve().parents[2]
BRANCH = 'lzy75/a161-sr-diag-k248'


class SRDepthDeliveryTests(unittest.TestCase):
    git = shared.DeliveryTests.git
    invoke = shared.DeliveryTests.invoke
    assert_success = shared.DeliveryTests.assert_success

    def setUp(self):
        shared.DeliveryTests.setUp(self)
        fixture = self.source/'projects/run_a161_sr_diag_k248.sh'
        shutil.copyfile(self.source/'projects/run_a161_scalar_anchor.sh', fixture)
        self.git('-C', self.source, 'add', fixture)
        self.git('-C', self.source, 'commit', '-qm', 'ImageNet depth')
        self.pin = self.git('-C', self.source, 'rev-parse', 'HEAD')
        self.parent = self.git('-C', self.source, 'rev-parse', 'HEAD^')
        self.git('-C', self.source, 'branch', BRANCH, self.pin)
        self.git('-C', self.source, 'push', '-q', self.remote, BRANCH)
        self.git('-C', self.remote, 'symbolic-ref', 'HEAD', f'refs/heads/{BRANCH}')
        self.bootstrap.write_text((REPO/'scripts/bootstrap_a161_sr_diag_k248.sh').read_text()
                                  .replace('f2474b64994c49cb082e5803301c6381aa3582ef', self.parent)
                                  .replace('e87e714d248b6ecb9594c745416c5fe967f31570', self.base))
        self.env.update(A161_SR_DEPTH_OUTPUT=str(self.root/'output'), NO_PROXY='example.org',
                        GIT_PROXY_COMMAND='false', GIT_CONFIG_PARAMETERS="'http.proxy=http://127.0.0.1:9'")
        git_shim = self.root/'bin/git'
        git_shim.write_text(git_shim.read_text()
                            .replace("urls = {", "urls = {'ssh://git@github.com:22/lzy75/ZAPS.git': '22', ")
                            .replace("        transport = urls[url]", "        transport = urls[url]\n"
                                     "        assert all(k not in os.environ for k in "
                                     "('NO_PROXY','GIT_PROXY_COMMAND','GIT_CONFIG_PARAMETERS'))"))

    def test_local_clone_uses_fixed_ref_and_detaches_without_network(self):
        call = self.invoke(self.bootstrap, self.pin, FAIL_TRANSPORT='22,443,https')
        self.assert_success(call)
        self.assertIn('validated full object closure', call.stdout)
        self.assertIn('9 GiB (9216 MiB)', call.stdout)
        self.assertIn('isolated run', call.stdout)
        self.assertFalse(self.trace.exists())
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')

    def test_incremental_fallback_and_branch_mismatch(self):
        cache = self.root/'old'
        self.git('clone', '-q', '-b', 'base', '--single-branch', self.remote.as_uri(), cache)
        env = dict(A161_ANCHOR_SERVER_CHECKOUT=str(cache), FAIL_TRANSPORT='22,443')
        call = self.invoke(self.bootstrap, self.pin, **env)
        self.assert_success(call)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'fetch 443', 'fetch https'])
        wrong = self.invoke(self.bootstrap, self.base, **env)
        self.assertEqual(wrong.returncode, 66, msg=wrong.stdout + wrong.stderr)
        self.assertIn('Fixed ref mismatch', wrong.stdout)
        self.assertIn('incomplete during bootstrap', wrong.stdout)
        self.assertNotIn('isolated run', wrong.stdout)
        self.assertEqual(self.git('-C', cache, 'rev-parse', 'HEAD'), self.base)

    def test_shallow_seed_recovers_at_ssh_443_without_altering_source(self):
        shallow = self.root/'shallow'
        self.git('clone', '-q', '--depth=1', self.remote.as_uri(), shallow)
        call = self.invoke(self.bootstrap, self.pin, A161_ANCHOR_SERVER_CHECKOUT=str(shallow), FAIL_TRANSPORT='22')
        self.assert_success(call)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'fetch 443'])
        self.assertIn('isolated run', call.stdout)
        self.assertEqual(self.git('-C', shallow, 'rev-parse', '--is-shallow-repository'), 'true')

    def test_sync_whitelist_and_concurrent_latest_sync_updates(self):
        run = shared.DeliveryTests.fixture_run(self)
        for arm in ('K2', 'K4', 'K8'):
            (run/f'representative/imagenet_super_resolution_00000_{arm}.png').write_bytes(arm.encode())
        (run/'representative/imagenet_super_resolution_00001_K8.png').write_bytes(b'not whitelisted')
        (run/'representative/ffhq_super_resolution_00020_K8.png').write_bytes(b'not whitelisted')
        publisher = REPO/'projects/utils/sync_a161_scalar_anchor.sh'
        opts = dict(INJECT_RACE='1', EXPECTED_TIMEOUT='180')
        call = self.invoke(publisher, run, 'sr-diag-k248', **opts)
        self.assert_success(call)
        self.assertIn('rejected', call.stderr)
        prefix = f'synced_results/diag_a161_sr_diag_k248/{run.name}'
        files = {'SUMMARY.txt', 'summary.json', 'paired_per_image.csv',
                 *(f'representative/imagenet_super_resolution_00000_{arm}.png' for arm in ('K2', 'K4', 'K8'))}
        actual = self.git('-C', self.remote, 'ls-tree', '-r', '--name-only', shared.RESULTS).splitlines()
        self.assertEqual(set(actual), {'kept.txt', *(f'{prefix}/{name}' for name in files)})
        self.assert_success(self.invoke(publisher, run, 'sr-diag-k248', **opts))
        (run/'summary.json').write_text('{}')
        self.assertEqual(self.invoke(publisher, run, 'sr-diag-k248', **opts).returncode, 65)

    def test_launcher_cpu_gate_and_publication_exit_semantics(self):
        checkout = self.root/'launcher'
        (checkout/'projects/utils').mkdir(parents=True)
        for path in ('projects/run_a161_sr_diag_k248.sh', 'projects/utils/sync_a161_scalar_anchor.sh'):
            shutil.copyfile(REPO/path, checkout/path)
        self.git('init', '-q', checkout)
        self.git('-C', checkout, '-c', 'user.name=Fixture', '-c', 'user.email=f@example.com', 'commit', '-qm', 'test', '--allow-empty')
        pin = self.git('-C', checkout, 'rev-parse', 'HEAD')
        python = self.root/'fake-python'
        python.write_text('#!/usr/bin/env bash\n[[ $3 == sr-diag-k248 ]] || exit 99\n'
                          'printf "%s=%s\\n" "$4" "$CUDA_VISIBLE_DEVICES"\n'
                          'if [[ $4 == preflight ]]; then exit "${EXIT_PREFLIGHT:-0}"; fi\nexit "${EXIT_RUN:-0}"\n')
        python.chmod(0o755)
        for name, cpu, run, code in (('cpuFail', '17', '0', 17), ('gpuFail', '0', '42', 42), ('syncFail', '0', '0', 0)):
            with self.subTest(name=name):
                result = self.root/f'20261210T121200Z-{name}'
                result.mkdir()
                call = self.invoke(checkout/'projects/run_a161_sr_diag_k248.sh', result, pin,
                                   A161_ANCHOR_PYTHON=str(python), A161_SR_DEPTH_GPU='1', A161_SR_DEPTH_SYNC='1',
                                   FAIL_TRANSPORT='22,443,https', EXPECTED_TIMEOUT='180', EXIT_PREFLIGHT=cpu, EXIT_RUN=run)
                self.assertEqual(call.returncode, code, msg=call.stdout + call.stderr)
                self.assertIn('preflight=\n', call.stdout)
                if cpu == '0':
                    self.assertGreater(call.stdout.index('run=1'), call.stdout.index('preflight='))
                else:
                    self.assertNotIn('run=1', call.stdout)
                self.assertIn('result push failed', call.stderr)
                summary = json.loads((result/'summary.json').read_text())
                self.assertEqual(summary['exit_code'], code)
                self.assertEqual(summary['planned_cases'], 10)


if __name__ == '__main__':
    unittest.main()
