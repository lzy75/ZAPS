"""Exercise the Ubuntu launcher and publication against isolated Git repositories."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
BRANCH = 'lzy75/a161-scalar-anchored-k1'
RESULTS = 'results/latest-sync'
BOOTSTRAP = REPO/'scripts/bootstrap_a161_scalar_anchor.sh'
SYNC = REPO/'projects/utils/sync_a161_scalar_anchor.sh'
LAUNCH = REPO/'projects/run_a161_scalar_anchor.sh'
REAL_GIT = shutil.which('git')

GIT_SHIM = '''#!/usr/bin/env python3
import os, pathlib, subprocess, sys
a = sys.argv[1:]
urls = {'git@github.com:lzy75/ZAPS.git': '22', 'ssh://git@github.com:22/lzy75/ZAPS.git': '22',
        'ssh://git@ssh.github.com:443/lzy75/ZAPS.git': '443',
        'https://github.com/lzy75/ZAPS.git': 'https'}
for n, url in enumerate(a):
    if url in urls:
        transport = urls[url]
        assert all(name not in os.environ for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'))
        assert os.environ['GIT_CONFIG_COUNT'] == '2'
        assert [os.environ[f'GIT_CONFIG_KEY_{i}'] for i in (0, 1)] == ['http.proxy','https.proxy']
        assert all(os.environ[f'GIT_CONFIG_VALUE_{i}'] == '' for i in (0, 1))
        operation = 'fetch' if 'fetch' in a else 'push'
        with open(os.environ['TRANSPORT_TRACE'], 'a') as log: print(operation, transport, file=log)
        if operation == 'fetch' and os.getenv('CACHED_OBJECT'):
            git = os.environ['REAL_GIT']
            assert pathlib.Path('.git/objects/info/alternates').is_file()
            subprocess.check_call([git, 'cat-file', '-e', os.environ['CACHED_OBJECT']])
        if transport in os.getenv('FAIL_TRANSPORT', '').split(','): sys.exit(1)
        if operation == 'fetch': assert '--progress' in a
        if operation == 'push': assert not any(s.startswith('--force') or s.startswith('+') for s in a)
        if operation == 'push' and os.getenv('INJECT_RACE') == '1':
            lock = pathlib.Path(os.environ['RACE_LOCK'])
            try:
                lock.touch(exist_ok=False)
            except FileExistsError:
                pass
            else:
                real, remote = os.environ['REAL_GIT'], os.environ['GIT_REMOTE']
                branch = 'refs/heads/results/latest-sync'
                def call(*args): return subprocess.check_output([real, '-C', remote, *args], text=True).strip()
                old = call('rev-parse', branch)
                tree = call('rev-parse', old + '^{tree}')
                raced = call('-c', 'user.name=Race', '-c', 'user.email=race@example.com', 'commit-tree', tree, '-p', old, '-m', 'parallel writer')
                call('update-ref', branch, raced, old)
        a[n] = os.environ['GIT_REMOTE']
        break
os.execv(os.environ['REAL_GIT'], [os.environ['REAL_GIT'], *a])
'''
TIMEOUT_SHIM = '''#!/usr/bin/env bash
set -euo pipefail
[[ $1 == -k && $2 == 5 && $3 == "${EXPECTED_TIMEOUT:-30}" ]]
shift 3
exec "$@"
'''


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='a161-anchor-git-')
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.remote = self.root/'upstream.git'
        self.source = self.root/'source'
        self.git('init', '-q', '--bare', self.remote)
        self.git('init', '-q', self.source)
        self.git('-C', self.source, 'config', 'user.name', 'Fixture')
        self.git('-C', self.source, 'config', 'user.email', 'fixture@example.com')
        (self.source/'kept.txt').write_text('existing\n')
        self.git('-C', self.source, 'add', '.')
        self.git('-C', self.source, 'commit', '-qm', 'initial')
        self.base = self.git('-C', self.source, 'rev-parse', 'HEAD')
        self.git('-C', self.source, 'push', '-q', self.remote, f'{self.base}:refs/heads/{RESULTS}')
        self.git('-C', self.source, 'branch', 'base', self.base)
        fixture = self.source/'projects/run_a161_scalar_anchor.sh'
        fixture.parent.mkdir()
        fixture.write_text('test "$(git -C "$(dirname "$0")/.." rev-parse HEAD)" = "$2"\n'
                           'test -z "$(git -C "$(dirname "$0")/.." symbolic-ref -q HEAD)"\n'
                           'printf "isolated run %s %s\\n" "$1" "$2"\n')
        self.git('-C', self.source, 'add', '.')
        self.git('-C', self.source, 'commit', '-qm', 'experiment')
        self.pin = self.git('-C', self.source, 'rev-parse', 'HEAD')
        self.git('-C', self.source, 'branch', BRANCH, self.pin)
        self.git('-C', self.source, 'push', '-q', self.remote, BRANCH, 'base')
        self.git('-C', self.remote, 'symbolic-ref', 'HEAD', f'refs/heads/{BRANCH}')
        self.bootstrap = self.root/'bootstrap.sh'
        self.bootstrap.write_text(BOOTSTRAP.read_text().replace('e87e714d248b6ecb9594c745416c5fe967f31570', self.base))
        tools = self.root/'bin'; tools.mkdir()
        for name, contents in (('git', GIT_SHIM), ('timeout', TIMEOUT_SHIM)):
            executable = tools/name
            executable.write_text(contents)
            executable.chmod(0o755)
        self.trace = self.root/'transport.log'
        self.env = dict(os.environ, PATH=f'{tools}:{os.environ["PATH"]}', REAL_GIT=REAL_GIT,
                        A161_ANCHOR_SERVER_CHECKOUT=str(self.source), A161_ANCHOR_OUTPUT=str(self.root/'output'),
                        GIT_REMOTE=str(self.remote), TRANSPORT_TRACE=str(self.trace), RACE_LOCK=str(self.root/'raced'))
        for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
            self.env[name] = 'http://127.0.0.1:10809'

    def git(self, *args):
        return subprocess.check_output([REAL_GIT, *args], text=True).strip()

    def invoke(self, script, *args, **env):
        return subprocess.run(['bash', script, *args], text=True, capture_output=True, timeout=30,
                              env=dict(self.env, **env))

    def assert_success(self, call):
        self.assertEqual(call.returncode, 0, msg=call.stdout + call.stderr)

    def test_full_cache_reused_with_verified_closure_without_transport(self):
        call = self.invoke(self.bootstrap, self.pin, FAIL_TRANSPORT='22,443,https')
        self.assert_success(call)
        self.assertIn('validated full object closure', call.stdout)
        self.assertIn('9 GiB (9216 MiB)', call.stdout)
        self.assertIn('isolated run', call.stdout)
        self.assertFalse(self.trace.exists())
        self.assertEqual(self.git('-C', self.source, 'rev-parse', 'HEAD'), self.pin)
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')

    def test_shallow_source_healed_with_incremental_ssh_443_fallback(self):
        shallow = self.root/'shallow'
        self.git('clone', '-q', '--depth=1', self.remote.as_uri(), shallow)
        self.assertEqual(self.git('-C', shallow, 'rev-parse', '--is-shallow-repository'), 'true')
        call = self.invoke(self.bootstrap, self.pin, A161_ANCHOR_SERVER_CHECKOUT=str(shallow), FAIL_TRANSPORT='22')
        self.assert_success(call)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'fetch 443'])
        self.assertIn('isolated run', call.stdout)
        self.assertEqual(self.git('-C', shallow, 'rev-parse', '--is-shallow-repository'), 'true')

    def test_incremental_https_after_both_ssh_routes_fail(self):
        cache = self.root/'base'
        self.git('clone', '-q', '-b', 'base', '--single-branch', self.remote.as_uri(), cache)
        call = self.invoke(self.bootstrap, self.pin, A161_ANCHOR_SERVER_CHECKOUT=str(cache), FAIL_TRANSPORT='22,443',
                           A161_ANCHOR_PRESET='boundary_blur')
        self.assert_success(call)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'fetch 443', 'fetch https'])
        self.assertIn('6 GiB (6144 MiB)', call.stdout)

    def test_wrong_pin_refuses_to_launch(self):
        call = self.invoke(self.bootstrap, self.base)
        self.assertEqual(call.returncode, 66, msg=call.stdout + call.stderr)
        self.assertIn('Fixed ref mismatch', call.stdout)
        self.assertNotIn('isolated run', call.stdout)

    def fixture_run(self, suffix='a'):
        run = self.root/f'20261209T121200Z-{suffix}'
        (run/'representative').mkdir(parents=True)
        (run/'SUMMARY.txt').write_text('A161 incomplete\n')
        (run/'summary.json').write_text('{"status":"incomplete"}\n')
        (run/'paired_per_image.csv').write_text('image\n00000\n')
        (run/'representative/imagenet_super_resolution_00000_K1.png').write_bytes(b'reconstruction')
        (run/'representative/private.png').write_bytes(b'private PNG')
        (run/'run.log').write_text('local log')
        (run/'observations.pt').write_text('local tensor')
        (run/'representative/imagenet_super_resolution_00000_scalar.png').symlink_to(run/'run.log')
        return run

    def test_sync_whitelist_and_same_run_protects_prior_archive(self):
        run = self.fixture_run()
        sync_env = dict(EXPECTED_TIMEOUT='180')
        self.assert_success(self.invoke(SYNC, run, FAIL_TRANSPORT='22,443', **sync_env))
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'fetch 443', 'fetch https', 'push https'])
        prefix = f'synced_results/diag_a161_scalar_anchor/{run.name}'
        tree = self.git('-C', self.remote, 'ls-tree', '-r', '--name-only', RESULTS).splitlines()
        self.assertEqual(set(tree), {'kept.txt', f'{prefix}/SUMMARY.txt', f'{prefix}/summary.json',
                                    f'{prefix}/paired_per_image.csv', f'{prefix}/representative/imagenet_super_resolution_00000_K1.png'})
        self.assertIn('incomplete', self.git('-C', self.remote, 'show', f'{RESULTS}:{prefix}/summary.json'))
        self.assert_success(self.invoke(SYNC, run, **sync_env))
        (run/'SUMMARY.txt').write_text('attempt to overwrite')
        self.assertEqual(self.invoke(SYNC, run, **sync_env).returncode, 65)

    def test_first_sync_fetch_has_local_objects_and_uses_configurable_budget(self):
        refs = self.git('-C', self.source, 'show-ref')
        run = self.fixture_run()
        cached_blob = self.git('-C', self.source, 'rev-parse', f'{self.base}:kept.txt')
        call = self.invoke(SYNC, run, CACHED_OBJECT=cached_blob,
                           A161_ANCHOR_SYNC_TIMEOUT_SECONDS='240', EXPECTED_TIMEOUT='240')
        self.assert_success(call)
        self.assertIn('reuses Git objects', call.stdout)
        self.assertEqual(self.trace.read_text().splitlines(), ['fetch 22', 'push 22'])
        self.assertEqual(self.git('-C', self.source, 'show-ref'), refs)
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')
        self.assertEqual(self.git('-C', self.remote, 'rev-parse', f'{RESULTS}^'), self.base)

    def test_sync_without_local_checkout_preserves_an_existing_run(self):
        previous, current = self.fixture_run('old'), self.fixture_run('new')
        sync_env = dict(A161_ANCHOR_SERVER_CHECKOUT=str(self.root/'absent'), EXPECTED_TIMEOUT='180')
        self.assert_success(self.invoke(SYNC, previous, **sync_env))
        previous_path = f'synced_results/diag_a161_scalar_anchor/{previous.name}'
        tree = self.git('-C', self.remote, 'rev-parse', f'{RESULTS}:{previous_path}')
        self.assert_success(self.invoke(SYNC, current, **sync_env))
        self.assertEqual(self.git('-C', self.remote, 'rev-parse', f'{RESULTS}:{previous_path}'), tree)

    def test_sync_recovers_a_real_non_fast_forward_without_overwriting_parent(self):
        run = self.fixture_run()
        call = self.invoke(SYNC, run, INJECT_RACE='1', EXPECTED_TIMEOUT='180')
        self.assert_success(call)
        self.assertIn('rejected', call.stderr)
        self.assertEqual(self.git('-C', self.remote, 'log', '-2', '--format=%s', RESULTS).splitlines()[-1], 'parallel writer')

    def test_launch_cpu_first_sync_failure_preserves_original_exit(self):
        run = self.root/'20261209T121200Z-launch'; run.mkdir()
        checkout = self.root/'launcher'; (checkout/'projects/utils').mkdir(parents=True)
        shutil.copyfile(LAUNCH, checkout/'projects/run_a161_scalar_anchor.sh')
        shutil.copyfile(SYNC, checkout/'projects/utils/sync_a161_scalar_anchor.sh')
        self.git('init', '-q', checkout)
        self.git('-C', checkout, '-c', 'user.name=Fixture', '-c', 'user.email=f@example.com', 'commit', '-qm', 'test', '--allow-empty')
        pin = self.git('-C', checkout, 'rev-parse', 'HEAD')
        python = self.root/'fake-python'
        python.write_text('#!/usr/bin/env bash\nprintf "%s=%s\\n" "$4" "$CUDA_VISIBLE_DEVICES"\n'
                          'if [[ $4 == preflight ]]; then exit 0; fi\nexit 42\n')
        python.chmod(0o755)
        call = self.invoke(checkout/'projects/run_a161_scalar_anchor.sh', run, pin, A161_ANCHOR_PYTHON=str(python),
                           A161_ANCHOR_GPU='7', A161_ANCHOR_SYNC='1', FAIL_TRANSPORT='22,443,https', EXPECTED_TIMEOUT='180')
        self.assertEqual(call.returncode, 42, msg=call.stdout + call.stderr)
        self.assertIn('preflight=\n', call.stdout)
        self.assertIn('run=7\n', call.stdout)
        self.assertLess(call.stdout.index('preflight='), call.stdout.index('run=7'))
        self.assertIn('result push failed', call.stderr)
        self.assertEqual(json.loads((run/'summary.json').read_text())['status'], 'incomplete')


if __name__ == '__main__':
    unittest.main()
