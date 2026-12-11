"""Isolated Git fixtures for Route C launch and append-only publication."""
import re
import shutil
import subprocess
import unittest

from utils import test_a161_scalar_anchor_delivery as shared

LAUNCHER = 'projects/run_a163_sign_projection.sh'
PUBLISHER = 'projects/utils/sync_a161_scalar_anchor.sh'
DRAFT = 'projects/reports/20261211_a163_sign_projection/ubuntu_command_draft_v1.md'


class ProjectionDeliveryTests(unittest.TestCase):
    git = shared.DeliveryTests.git
    invoke = shared.DeliveryTests.invoke
    assert_success = shared.DeliveryTests.assert_success
    setUp = shared.DeliveryTests.setUp

    def test_five_line_ubuntu_command_orders_transports_and_locks_detached_pin(self):
        branch = 'refs/heads/lzy75/imagenet-sign-projection-k1'
        fixture = self.source/LAUNCHER
        fixture.write_text('set -eu\n'
                           'test "$(git -C "$(dirname "$0")/.." rev-parse HEAD)" = "$1"\n'
                           'test -z "$(git -C "$(dirname "$0")/.." symbolic-ref -q HEAD)"\n'
                           'printf "bootstrap GPU=%s pin=%s\\n" "$A163_GPU" "$1"\n')
        self.git('-C', self.source, 'add', LAUNCHER)
        self.git('-C', self.source, 'commit', '-qm', 'Route C fixture')
        pin = self.git('-C', self.source, 'rev-parse', 'HEAD')
        self.git('-C', self.source, 'commit', '-qm', 'Evidence commit', '--allow-empty')
        self.git('-C', self.source, 'push', '-q', self.remote, f'HEAD:{branch}')
        cached_head = self.git('-C', self.source, 'rev-parse', 'HEAD')
        block, = re.findall(r'```bash\n(.*?)\n```', (shared.REPO/DRAFT).read_text(), flags=re.DOTALL)
        self.assertEqual(len(block.splitlines()), 5)
        self.assertEqual(subprocess.run(['bash', '-n'], input=block, text=True).returncode, 0)
        body = re.sub(r'(?m)^pin=[a-f0-9]{40};', f'pin={pin};', block)
        script = self.root/'ubuntu.sh'
        script.write_text(body)
        self.env.pop('A163_GPU', None)
        for failures, expected, override in (('', ['fetch 22'], {}), ('22', ['fetch 22', 'fetch 443'], {'A163_GPU':'4'}),
                                             ('22,443', ['fetch 22', 'fetch 443', 'fetch https'], {})):
            self.trace.write_text('')
            result = self.invoke(script, FAIL_TRANSPORT=failures, **override)
            self.assert_success(result)
            self.assertEqual(self.trace.read_text().splitlines(), expected)
            self.assertIn(f'bootstrap GPU={override.get("A163_GPU", "1")} pin={pin}', result.stdout)
        unavailable = self.invoke(script, FAIL_TRANSPORT='22,443,https')
        self.assertNotEqual(unavailable.returncode, 0)
        self.assertNotIn('bootstrap GPU=', unavailable.stdout)
        script.write_text(body.replace(pin, 'a'*40))
        invalid = self.invoke(script)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertNotIn('bootstrap GPU=', invalid.stdout)
        self.assertEqual(self.git('-C', self.source, 'rev-parse', 'HEAD'), cached_head)
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')

    def test_archive_only_three_summaries_and_six_representatives(self):
        run = shared.DeliveryTests.fixture_run(self)
        pngs = {f'representative/imagenet_{task}_00000_{arm}.png'
                for task in ('super_resolution', 'motion_deblur') for arm in ('scalar', 'K1', 'route_c')}
        for name in pngs:
            path = run/name
            if path.is_symlink():
                path.unlink()
            path.write_bytes(name.encode())
        (run/'representative/imagenet_motion_deblur_00001_route_c.png').write_bytes(b'out of scope')
        (run/'route_c.pt').write_bytes(b'private tensor')
        flags = dict(FAIL_TRANSPORT='22,443', EXPECTED_TIMEOUT='180', INJECT_RACE='1')
        sync = shared.REPO/PUBLISHER
        result = self.invoke(sync, run, 'sign-projection', **flags)
        self.assert_success(result)
        self.assertIn('rejected', result.stderr)
        self.assertIn('push https', self.trace.read_text())
        prefix = f'synced_results/diag_a163_sign_projection/{run.name}'
        expected = {'summary.json', 'SUMMARY.txt', 'paired_per_image.csv', *pngs}
        remote_files = self.git('-C', self.remote, 'ls-tree', '-r', '--name-only', shared.RESULTS).splitlines()
        self.assertEqual(set(remote_files), {'kept.txt', *(f'{prefix}/{name}' for name in expected)})
        self.assert_success(self.invoke(sync, run, 'sign-projection', **flags))
        (run/'summary.json').write_text('{}')
        self.assertEqual(self.invoke(sync, run, 'sign-projection', **flags).returncode, 65)
        self.assertEqual(self.git('-C', self.source, 'status', '--porcelain'), '')

    def test_launcher_default_override_and_failure_exit(self):
        for path in (LAUNCHER, PUBLISHER):
            target = self.source/path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(shared.REPO/path, target)
        self.git('-C', self.source, 'add', LAUNCHER, PUBLISHER)
        self.git('-C', self.source, 'commit', '-qm', 'Route C fixture')
        pin = self.git('-C', self.source, 'rev-parse', 'HEAD')
        worktree = self.root/'detached'
        self.git('-C', self.source, 'worktree', 'add', '--detach', worktree, pin)
        python = self.root/'python-stub'
        python.write_text('#!/usr/bin/env bash\n[[ $3 == sign-projection && ${10} == imagenet-sr-motion ]] || exit 99\n'
                          'printf "%s=%s\\n" "$4" "$CUDA_VISIBLE_DEVICES"\n'
                          'if [[ $4 == preflight ]]; then exit "${EXIT_PREFLIGHT:-0}"; fi\n'
                          'printf "Native fixture summary\\n" > "$6/SUMMARY.txt"\n'
                          'printf "{}\\n" > "$6/summary.json"\nexit "${EXIT_RUN:-0}"\n')
        python.chmod(0o755)
        self.env.pop('A163_GPU', None)
        for label, expected, overrides in (
                ('cpuFail', 17, dict(EXIT_PREFLIGHT='17')),
                ('gpuGateFail', 42, dict(EXIT_RUN='42', A163_GPU='4')),
                ('default', 0, {})):
            with self.subTest(label=label):
                output = self.root/label
                call = self.invoke(worktree/LAUNCHER, pin, A163_OUTPUT=str(output), A161_ANCHOR_PYTHON=str(python),
                                   FAIL_TRANSPORT='22,443,https', EXPECTED_TIMEOUT='180', **overrides)
                self.assertEqual(call.returncode, expected, msg=call.stdout+call.stderr)
                self.assertIn('preflight=\n', call.stdout)
                self.assertEqual('run=' in call.stdout, label != 'cpuFail')
                if label != 'cpuFail':
                    self.assertIn(f'run={overrides.get("A163_GPU", "1")}\n', call.stdout)
                self.assertIn('WARNING A163 result push failed', call.stderr)
                self.assertEqual(len(list(output.glob('*/SUMMARY.txt'))), 1)
        self.assertEqual(self.invoke(worktree/LAUNCHER, self.base).returncode, 1)
