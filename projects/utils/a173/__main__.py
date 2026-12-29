"""Server-only, reviewed A173 launcher. No sampling during module import."""
import argparse
import fcntl
from pathlib import Path
import re
import sys
import traceback

from .plan import BATCHES, CARD, REPO, digest, require
from .approval import verify
from . import accounting, link
from .records import read, run, save
from .sync import publish, verified


def approved(pin=None):
    return verify(REPO, CARD, CARD.read_text(), pin)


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
        approved(args.pin)
        if (root.parent/'.linked').exists():
            # Audit previously sealed siblings before a resumed queue can do more work.
            for batch in BATCHES:
                other = link.sibling(root,batch)
                if other == root or not other.exists():
                    continue
                require(not other.is_symlink(), 'Unsafe sibling path')
                if (other/'publish').exists():
                    recovering = read(other/'status.json')['status'] == 'sealed'
                    verified(other,batch,args.pin,recovering=recovering)
                elif batch in ('P2','P3') and (other/'resolved_config.json').exists():
                    cfg = read(other/'resolved_config.json')
                    parent = link.parent(other,batch,args.pin)
                    require(cfg['dependency'] == link.mode(parent), 'Sibling P0 changed')
                    link.compatible(cfg,cfg['cases'],parent)
        if not (root/'publish').exists():
            if (root.parent/'.linked').exists():
                accounting.queue_space(root)
            from .runtime import Production
            run(root, args.batch, Production(root, args.pin, args.gpu))
        elif read(root/'status.json').get('status') == 'sealed':
            state = read(root/'status.json')
            verified(root, args.batch, args.pin, recovering=True)
            save(root/'status.json', dict(state, status='complete', recovered=True))
        verified(root, args.batch, args.pin)  # Local damage is not a network retry.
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
