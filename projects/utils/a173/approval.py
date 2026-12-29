"""An approval commit may only append the two reviews to a frozen candidate."""
from datetime import date
from hashlib import sha256
from pathlib import Path
import re
import subprocess

from .plan import require

MARKER = '## 本轮复评签批\n'
ROLES = ('测测独立初评', '鞭鞭方向把控')


def git(root, *args):
    result = subprocess.run(['git', '-C', str(root), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)
    require(not result.returncode, 'Review history unavailable')
    return result.stdout


def content(root, revision, card):
    """Return the exact candidate card and SHA256 of every other tracked entry."""
    name = card.relative_to(root).as_posix()
    listing = git(root, 'ls-tree', '-rz', '--full-tree', revision)
    other = b'\0'.join(line for line in listing.split(b'\0')
                       if not line.endswith(b'\t'+name.encode()))
    return git(root,'show',revision+':'+name), sha256(other).hexdigest()


def verify(root, card, text, pin):
    require(text.count(MARKER) == 1, 'Missing review boundary')
    body, _, signatures = text.partition(MARKER)
    lines = signatures.splitlines()
    require(len(lines) == 2 and signatures.endswith('\n'), 'Need exactly two reviews')
    last = date.min
    candidate = None
    for role, line in zip(ROLES, lines):
        fields = line.split('｜')
        require(len(fields) == 8 and fields[:2] == [role, '通过']
                and all(k.strip() for k in fields), 'Invalid or conflicting review: '+role)
        _, _, reviewer, day, ref, body_hash, files_hash, reason = fields
        require(re.fullmatch('[0-9a-f]{40}', ref) and (candidate is None or ref == candidate),
                'Reviews cover different or abbreviated commits')
        require(re.fullmatch(r'\d{4}-\d{2}-\d{2}', day) and last <= date.fromisoformat(day) <= date.today(),
                'Invalid review date or order')
        last = date.fromisoformat(day)
        if candidate is None:
            candidate = ref
            original, tree = content(root, candidate, card)
            require(original == (body+MARKER).encode(), 'Candidate card changed')
        require(sha256(original).hexdigest() == body_hash and files_hash == tree,
                'Stale review digest')
    head = git(root, 'rev-parse', 'HEAD').decode().strip()
    require(head == pin and not git(root, 'status', '--porcelain', '--untracked-files=all'),
            'Approval requires clean pinned checkout')
    # Accept either one append of both reviews or two successive appends.
    cursor, n = head, 2
    while cursor != candidate:
        require(n > 0, 'Unexpected extra commit after review')
        committed, actual = content(root, cursor, card)
        require(actual == tree and committed == original+(''.join(x+'\n' for x in lines[:n])).encode(),
                'Only the signed review lines may change')
        parents = git(root, 'rev-list','--parents','-n','1',cursor).decode().split()
        require(len(parents) == 2, 'Expected linear review commits')
        cursor, n = parents[1], n-1
    require(n < 2, 'No appended review commit')
    return dict(candidate=candidate, body_sha256=body_hash, tree_sha256=tree)
