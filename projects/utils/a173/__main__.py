"""Server-only, reviewed A173 launcher. No sampling during module import."""
import argparse
import fcntl
from pathlib import Path
import re
import sys
import traceback

from .plan import BATCHES, CARD, digest, require
from .records import read, run, save
from .sync import publish


def approved():
    lines = CARD.read_text().splitlines()
    for heading in ('测测独立初评', '鞭鞭方向把控'):
        require(any(line.startswith(heading+'｜通过｜') and len(line.split('｜')) >= 5
                    and all(part.strip() for part in line.split('｜')) for line in lines),
                'Missing signed review: '+heading)


def dispatch(args):
    root = args.root
    require(root.is_absolute() and not root.is_symlink(), 'Unsafe output path')
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = dict(pin=args.pin, batch=args.batch, card_sha256=digest(CARD))
        source = root/'identity.json'
        if not source.exists():
            require(not any(p.name not in {'.lock', 'logs'} for p in root.iterdir()),
                    'Existing output requires identity')
            save(source, name)
        require(read(source) == name, 'Run path belongs to different code or batch')
        approved()
        if not (root/'publish').exists():
            from .runtime import Production
            run(root, args.batch, Production(root, args.pin, args.gpu))
        elif read(root/'status.json').get('status') == 'sealed':
            state = read(root/'status.json')
            require(state['manifest'] == digest(root/'publish/manifest.json'), 'Damaged seal')
            save(root/'status.json', dict(state, status='complete', recovered=True))
        print((root/'publish/SUMMARY.txt').read_text(), flush=True)
        try:
            publish(root, args.batch, args.pin)
        except Exception:
            print('A173 experiment complete. Sync incomplete. Local files:', root, file=sys.stderr)
            traceback.print_exc()
            return 75
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--batch', choices=BATCHES, required=True)
    parser.add_argument('--gpu', required=True)
    parser.add_argument('--pin', required=True)
    args = parser.parse_args()
    require(re.fullmatch('[a-f0-9]{40}', args.pin), 'Need a full pin')
    sys.exit(dispatch(args))
