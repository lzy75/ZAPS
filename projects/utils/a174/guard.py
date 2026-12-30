"""Stdlib-only launch and checkpoint guards. Also read directly from the pinned Git blob."""
import fcntl
from hashlib import sha256
import json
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
    """Only replace a regular file inside an existing, checked directory."""
    directory(path.parent)
    if os.path.lexists(path):
        regular(path)
    fd, temporary = tempfile.mkstemp(prefix='.'+path.name+'-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(data, f, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2)
            f.write('\n')
        os.replace(temporary, path)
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


if __name__ == '__main__':
    bootstrap(Path(sys.argv[1]), *sys.argv[2:])
