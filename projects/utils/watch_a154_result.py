"""Wait for the A154 PiGDM 4x SR retry and optionally publish its aggregate."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/data0/lzy/ZAPS-results/diag_a154_depth_holdout_sr_audit')
CELL = 'sr_audit_pigdm_super_resolution_r1'
BRANCH = 'results/a154-pigdm-sr-retry'
ARCHIVE = Path('projects/server_records/a154_pigdm_sr_r1/summary.json')
IDENTITY = dict(experiment='A154', mode='sr_audit', host='pigdm', task='super_resolution')


def read_status(source):
    with source.with_name('worker.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            active = True
        else:
            active = False
        data = source.read_bytes()
    report = json.loads(data)
    if any(report.get(key) != value for key, value in IDENTITY.items()):
        raise ValueError('A154 retry summary identity differs')
    status = report['status']
    if status == 'running' and not active:
        status = 'interrupted'
    elif status in ('complete', 'failed') and active:
        status = 'running'
    return report, status, sha256(data).hexdigest()


def wait_for_result(root, timeout):
    source = root / CELL / 'summary.json'
    deadline = time.monotonic() + timeout
    previous = None
    while True:
        try:
            report, status, digest = read_status(source)
        except FileNotFoundError:
            report, status, digest = {}, 'waiting_for_summary', None
        cases = len(report.get('cases', []))
        if (status, cases) != previous:
            print(f'A154 WATCH {status} {cases}/3', flush=True)
            previous = status, cases
        if status in ('complete', 'failed', 'interrupted'):
            return report, status, digest
        if status not in ('running', 'waiting_for_summary'):
            raise ValueError(f'Unexpected A154 status {status!r}')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('A154 retry has no terminal record yet')
        time.sleep(min(10, remaining))


def aggregate(report, status, digest):
    result = dict(**IDENTITY, cell=CELL, status=status,
                  completed_cases=len(report['cases']), source_sha256=digest)
    if status == 'complete':
        group = report['group']
        if result['completed_cases'] != 3 or group['images'] != 3:
            raise ValueError('Incomplete A154 projection audit')
        result['group'] = {key: int(group[key]) for key in
                           ('images', 'positions', 'response_reappears', 'diagnostic_H')}
        result['group']['mean_beta'] = float(group['mean_beta'])
        result['group']['mean_relative_response'] = {
            key: float(group['mean_relative_response'][key])
            for key in ('before', 'null_projected', 'support_restored')
        }
        result['cost'] = {key: int(report['cost'][key]) for key in ('forwards', 'input_vjp_attempts')}
    return (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()


def publish(payload, status, digest, repo=REPO):
    branch = BRANCH if status == 'complete' else f'{BRANCH}-{status}-{digest[:12]}'
    ref = 'refs/heads/' + branch
    stored = subprocess.run(['git', 'show', f'{ref}:{ARCHIVE}'], cwd=repo, capture_output=True)
    if stored.returncode == 0:
        if stored.stdout != payload:
            raise ValueError('A different A154 result is on the local results branch')
        commit = subprocess.check_output(['git', 'rev-parse', ref], cwd=repo, text=True).strip()
    else:
        # Build an archive-only tree so even unpublished server commits stay local.
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(folder) / 'index'))
            blob = subprocess.check_output(['git', 'hash-object', '-w', '--stdin'],
                                           cwd=repo, input=payload).strip().decode()
            subprocess.run(['git', 'update-index', '--add', '--cacheinfo',
                            f'100644,{blob},{ARCHIVE}'], cwd=repo, env=env, check=True)
            tree = subprocess.check_output(['git', 'write-tree'], cwd=repo, env=env,
                                           text=True).strip()
            commit = subprocess.check_output(['git', 'commit-tree', tree, '-m',
                                              'Archive A154 PiGDM SR retry aggregate'],
                                             cwd=repo, text=True).strip()
        subprocess.run(['git', 'update-ref', ref, commit, ''], cwd=repo, check=True)
    subprocess.run(['git', 'push', 'origin', f'{commit}:{ref}'], cwd=repo, check=True, timeout=60,
                   env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
    print(f'A154 ARCHIVE {commit} {branch}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    try:
        report, status, digest = wait_for_result(args.root, args.timeout)
        payload = aggregate(report, status, digest)
        print(payload.decode(), end='', flush=True)
        if args.publish:
            publish(payload, status, digest)
    except (OSError, ValueError, KeyError, TimeoutError, subprocess.SubprocessError) as error:
        parser.exit(1, f'A154 WATCH ERROR {error}\n')
    return 0 if status == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
