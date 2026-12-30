"""Reviewed server entry. No run or transport during import."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from utils.a173 import approval, sync
from utils.a173.plan import REPO, digest, require
from utils.a173.records import read, save
from . import run
from .plan import CARD, P0, matrix
from .sampling import Production


def publish(root, manifest):
    files = {}
    selected = ['SUMMARY.txt','paired_per_image.csv','statistics.json']
    selected.extend('representative/'+c['key']+'_'+a+'.png'
                    for c in matrix() if c['representative'] for a in c['arms'])
    for name in selected:
        data = (root/'publish'/name).read_bytes()
        require(sha256(data).hexdigest()==manifest[name], 'Changed during sync: '+name)
        files[name] = data
    prefix = 'synced_results/diag_a174_cond_gaussian/'+root.name
    errors = []
    for route, url, port in sync.ROUTES:
        try:
            with TemporaryDirectory(prefix='a174-sync-') as directory:
                git = sync.Git(directory,port)
                tip = sync.attempt(git, url, prefix, files)
            save(root/'sync.json', dict(status='verified', route=route, tip=tip, path=prefix, prior=errors))
            print('A174 sync verified',prefix,tip,flush=True)
            return
        except (sync.TransportError, OSError) as exc:
            errors.append(dict(route=route,error=str(exc)))
            print('A174 sync',route,str(exc),flush=True)
            save(root/'sync.json', dict(status='pending',attempts=errors))
    raise sync.TransportError('All routes failed')


def dispatch(args):
    root = args.root
    require(root.is_absolute() and not root.is_symlink() and re.fullmatch('[a-zA-Z0-9_-]{8,80}',root.name)
            and P0 not in (root.resolve(),*root.resolve().parents), 'Unsafe output root')
    approval.verify(REPO, CARD, CARD.read_text(), args.pin)
    root.mkdir(exist_ok=True, parents=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        expected = dict(pin=args.pin, gpu=args.gpu, card_sha256=digest(CARD), experiment='A174')
        marker = root/'identity.json'
        if not marker.exists():
            require(not any(p.name not in ('.lock','logs') for p in root.iterdir()), 'Missing identity')
            save(marker, expected)
        require(read(marker)==expected, 'Resume identity mismatch')
        if not (root/'publish').exists():
            run.execute(root, Production(root,args.pin,args.gpu))
        manifest = run.verified(root,args.pin)
        state = read(root/'status.json')
        if state['status']=='sealed':
            save(root/'status.json',dict(state,status='complete',recovered=True))
        print((root/'publish/SUMMARY.txt').read_text(), end='', flush=True)
        try:
            publish(root,manifest)
        except Exception as exc:
            print('WARNING A174 sync incomplete.',exc,'Local products:',root/'publish',file=sys.stderr,flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--gpu',required=True)
    options = parser.parse_args()
    require(re.fullmatch('[a-f0-9]{40}',options.pin), 'Need full release pin')
    sys.exit(dispatch(options))
