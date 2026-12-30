"""Stdlib-only launch and checkpoint guards. Also read directly from the pinned Git blob."""
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

CARD_PATH = 'projects/experiment_cards/A174_cond_gaussian_v1.md'
PARENT = Path('/data0/lzy/ZAPS-results/diag_a173_thesis20')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def directory(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_dir(),
            'Unsafe directory: '+str(path))


def regular(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Unsafe file: '+str(path))


def inspect_tree(root):
    """Reject redirects, special files and shared inodes before opening the run for writes."""
    directory(root)
    for path in root.iterdir():
        if stat.S_ISDIR(path.lstat().st_mode):
            inspect_tree(path)
        else:
            regular(path)


def save(path, data):
    raw = (json.dumps(data,allow_nan=False,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()
    return store(path,raw)


def store(path, raw):
    """Only replace a regular file inside an existing, checked directory."""
    expected = sha256(raw).hexdigest()
    directory(path.parent)
    if os.path.lexists(path):
        regular(path)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            require(f.write(raw)==len(raw), 'Short write')
        os.replace(temporary, path)
        return expected
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def identity(root, pin, gpu, card_sha):
    run = root.parent.name
    require(re.fullmatch('[A-Za-z0-9_-]{8,60}',run) and root.name == run+'-screen' and
            PARENT not in root.resolve().parents and re.fullmatch('[0-9a-f]{40}',pin),
            'Wrong A174 run directory or release')
    return dict(pin=pin, gpu=gpu, card_sha256=card_sha, experiment='A174', run=run)


def check(root, expected):
    if os.path.lexists(root.parent/'.queue.lock'):
        regular(root.parent/'.queue.lock')
    inspect_tree(root)
    if (root/'logs').exists():
        directory(root/'logs')
    marker = root/'identity.json'
    regular(marker)
    require(json.loads(marker.read_bytes()) == expected, 'Resume identity mismatch')


def checkpoint(root):
    """Read the interrupted batch without touching its status, logs or admission files."""
    def read(path):
        return json.loads(path.read_bytes())
    state, cfg, cases = root/'status.json', root/'resolved_config.json', root/'cases'
    if not state.exists():
        require(not cases.exists(), 'Missing checkpoint')
    if not cfg.exists():
        require(not state.exists() and not cases.exists(), 'Missing resume config')
        return None
    owner, prior = read(root/'identity.json'),read(cfg)
    require(prior['code']['commit']==owner['pin'] and prior['card_sha256']==owner['card_sha256'] and
            prior['device_binding']['requested']==owner['gpu'] and prior['precision']=='LEGACY_IEEE',
            'Checkpoint identity drift')
    if not state.exists():
        return prior
    status = read(state)
    require(status.get('status') in ('running','failed'), 'Not a resumable checkpoint')
    protocol = sha256(json.dumps(prior,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    require(status.get('protocol')==protocol, 'Checkpoint protocol drift')
    panel = {c['key']:c for c in prior['cases']}
    keys, done = list(panel),status.get('completed')
    require(type(done) is int and 0<=done<=len(keys) and
            status.get('active')==(keys[done] if done<len(keys) else 'seal'), 'Invalid recovery cursor')
    marked = [k for k in keys if (cases/k/'completed.json').exists()]
    # A crash can land after committing this one pointer but before advancing status.
    require(marked==keys[:len(marked)] and len(marked) in (done,done+1),
            'Interrupted success prefix is not contiguous')
    if cases.exists():
        require(all(p.name in keys[:done+1] and p.is_dir() for p in cases.iterdir()),
                'Unexpected case directory')
    for key in marked:
        path = cases/key
        marker = read(path/'completed.json')
        require(re.fullmatch('attempt-[A-Za-z0-9_-]+',marker['attempt']), 'Invalid attempt path')
        attempt = path/marker['attempt']
        require(not (attempt/'failure.json').exists() and
                sha256((attempt/'paired.json').read_bytes()).hexdigest()==marker['sha256'],
                'Invalid successful attempt')
    for folder in cases.glob('*/attempt-*'):
        failure = folder/'failure.json'
        if not failure.exists():
            if (folder/'run.json').exists():
                read(folder/'run.json')
            continue
        record = read(failure)
        cost = record['cost']
        require(record['case']==panel[folder.parent.name] and record['error'] and
                cost['lower_bound'] is True and isinstance(cost['counts'],dict) and
                all(math.isfinite(cost[k]) and cost[k]>=0 for k in
                    ('closed_sampling_seconds','closed_evaluation_seconds','elapsed_seconds')) and
                all(type(n) is int and n>=0 for n in cost['counts'].values()), 'Invalid failure ledger')
    return prior


def lock(root):
    directory(root)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def bootstrap(folder, pin, gpu, mode):
    """Shell already holds a read-only directory lock. Never adopt an existing directory."""
    directory(folder)
    root = folder/(folder.name+'-screen')
    card = subprocess.check_output(['git','cat-file','blob',pin+':'+CARD_PATH])
    expected = identity(root, pin, gpu, sha256(card).hexdigest())
    if mode == 'new':
        require(not any(folder.iterdir()), 'New run must be empty')
        root.mkdir()
        save(root/'identity.json',expected)
    else:
        require(mode == 'resume', 'Unknown launch mode')
        for path in folder.iterdir():
            if path.name == '.queue.lock':
                regular(path)
            else:
                require(path.name in ('checkout',root.name), 'Unexpected run entry')
                directory(path)
        check(root,expected)
        if not (root/'publish').exists():
            checkpoint(root)


if __name__ == '__main__':
    bootstrap(Path(sys.argv[1]), *sys.argv[2:])
