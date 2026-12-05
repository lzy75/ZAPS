"""Exercise the Ubuntu launcher and archive with a local bare Git remote."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


PROJECTS = Path(__file__).resolve().parents[1]
REF = 'refs/heads/results/latest-sync'
PREFIX = 'synced_results/diag_a161_imagenet_sr_depth/'
FAKE_PYTHON = """#!/usr/bin/env bash
set -euo pipefail
phase=$3
shift 3
while (($#)); do
    if [[ $1 == --root ]]; then run=$2; shift; fi
    shift
done
printf '%s\\n' "$phase card=${CUDA_VISIBLE_DEVICES:-empty}" >> "$run/simulated_calls.log"
printf '%s\\n' "SUMMARY $phase" > "$run/SUMMARY.txt"
printf '%s\\n' "{}" > "$run/summary.json"
if [[ $phase == preflight ]]; then
    [[ -z $CUDA_VISIBLE_DEVICES ]]
    exit "${SIM_PREFLIGHT_RC:-0}"
fi
[[ $CUDA_VISIBLE_DEVICES == 7 ]]
printf '%s\\n' "paired metrics" > "$run/paired.csv"
for name in bootstrap.log status.json gate.json resolved_config.json replay.json absolute.csv; do
    printf '%s\\n' "local evidence" > "$run/$name"
done
case_path="$run/cases/imagenet_super_resolution_00000_s1000"
mkdir -p "$case_path" "$run/representative"
for name in run.json scalar_trace.json K4_partial_trace.json scalar.pt; do
    printf '%s\\n' "local evidence" > "$case_path/$name"
done
for name in 00000_scalar 00000_K1 00000_K2 00000_K4 00000_GT 00001_K4; do
    printf '%s\\n' "PNG fixture" > "$run/representative/$name.png"
done
if [[ ${SIM_ARCHIVE_ERROR:-0} == 1 ]]; then
    rm -- "$run/paired.csv"
    ln -s /dev/null "$run/paired.csv"
fi
exit "${SIM_RUN_RC:-0}"
"""


class SyncTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = self.root/'repo'
        self.repo.mkdir()
        (self.repo/'projects/utils').mkdir(parents=True)
        self.launcher = self.repo/'projects/run_a161_sr_depth.sh'
        shutil.copy2(PROJECTS/self.launcher.name, self.launcher)
        shutil.copy2(PROJECTS/'utils/sync_a161_sr_depth.sh', self.repo/'projects/utils')
        self.origin = self.root/'origin.git'
        self.git(self.repo, 'init', '-q')
        self.git(self.repo, 'add', '.')
        self.git(self.repo, '-c', 'user.name=Test', '-c', 'user.email=test@example.invalid',
                 'commit', '-qm', 'Fixture')
        self.pin = self.git(self.repo, 'rev-parse', 'HEAD')
        self.git(self.root, 'clone', '-q', '--bare', str(self.repo), str(self.origin))
        self.git(self.origin, 'update-ref', REF, self.pin)
        self.python = self.root/'fake-python'
        self.python.write_text(FAKE_PYTHON)
        self.python.chmod(0o755)

    @staticmethod
    def git(directory, *args):
        result = subprocess.run(['git', '-C', str(directory), *args], check=True, text=True,
                                capture_output=True)
        return result.stdout.strip()

    def launch(self, name, mode, **extra):
        run = self.root/f'20261205T100000Z-{name}'
        run.mkdir()
        env = {key:value for key, value in os.environ.items() if not key.startswith('A161_DEPTH_')}
        env.update(A161_DEPTH_MODE=mode, A161_DEPTH_GPU='7', A161_DEPTH_PYTHON_BIN=str(self.python),
                   A161_DEPTH_SERVER_CHECKOUT=str(self.repo), A161_DEPTH_HTTPS_ORIGIN=str(self.origin),
                   A161_DEPTH_SSH_ORIGIN=str(self.origin), **extra)
        result = subprocess.run(['bash', str(self.launcher), str(run), self.pin],
                                cwd=self.repo, env=env, text=True, capture_output=True, timeout=25)
        return run, result

    def test_cpu_preflight_default_skips_sync_and_run_can_opt_out(self):
        cpu, preflight = self.launch('preflight', 'preflight')
        self.assertEqual(preflight.returncode, 0, preflight.stderr)
        self.assertIn('SUMMARY preflight', preflight.stdout)
        self.assertEqual((cpu/'simulated_calls.log').read_text().splitlines(), ['preflight card=empty'])
        self.assertFalse((cpu/'sync.log').exists())
        run, opted_out = self.launch('optout', 'run', A161_DEPTH_SYNC='0')
        self.assertEqual(opted_out.returncode, 0, opted_out.stderr)
        self.assertEqual((run/'simulated_calls.log').read_text().splitlines(),
                         ['preflight card=empty', 'run card=7'])
        self.assertFalse((run/'sync.log').exists())
        self.assertEqual(self.git(self.origin, 'rev-parse', REF), self.pin)

    def test_default_run_sync_is_exact_and_retains_local_evidence(self):
        run, result = self.launch('publish', 'run')
        self.assertEqual(result.returncode, 0, result.stderr)
        tip = self.git(self.origin, 'rev-parse', REF)
        self.assertEqual(self.git(self.origin, 'rev-parse', f'{tip}^'), self.pin)
        artifact_path = PREFIX + run.name
        actual = set(self.git(self.origin, 'ls-tree', '-r', '--name-only', tip, artifact_path).splitlines())
        expected = {'SUMMARY.txt', 'summary.json', 'paired.csv',
                    *(f'representative/00000_{arm}.png' for arm in ('scalar', 'K1', 'K2', 'K4'))}
        self.assertEqual(actual, {f'{artifact_path}/{name}' for name in expected})
        self.assertEqual(self.git(self.origin, 'show', f'{tip}:{artifact_path}/SUMMARY.txt'), 'SUMMARY run')
        self.assertTrue((run/'run.log').is_file())
        self.assertTrue((run/'replay.json').is_file())
        self.assertTrue((run/'cases/imagenet_super_resolution_00000_s1000/scalar_trace.json').is_file())

    def test_archive_failure_warns_and_keeps_experiment_exit_code(self):
        for exit_code in (0, 42):
            with self.subTest(exit_code=exit_code):
                run, result = self.launch(f'failure{exit_code}', 'run', SIM_RUN_RC=str(exit_code),
                                          SIM_ARCHIVE_ERROR='1')
                self.assertEqual(result.returncode, exit_code, result.stderr)
                self.assertIn('SUMMARY run', result.stdout)
                self.assertIn('WARNING archive sync exit=65', result.stderr)
                self.assertIn('Symlink in A161 results whitelist', (run/'sync.log').read_text())
        self.assertEqual(self.git(self.origin, 'rev-parse', REF), self.pin)


if __name__ == '__main__':
    unittest.main()
