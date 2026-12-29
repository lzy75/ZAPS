"""Publish only sealed A173 artifacts, using a temporary bare repository."""
import csv
import os
import re
import subprocess
import tempfile
import time

from .plan import CARD, digest, identity, matrix, require, totals
from .records import center_evidence, complete, flatten, pngs, read, save
from .accounting import billed

REF = 'refs/heads/results/latest-sync'
REMOTE = 'git@github.com:lzy75/ZAPS.git'
TLS = 'https://github.com/lzy75/ZAPS.git'
ROUTES = (('ssh22', REMOTE, 22), ('ssh443', REMOTE, 443), ('https', TLS, None))


def verified(root, batch, pin, *, recovering=False):
    pub = root/'publish'
    status = read(root/'status.json')
    require(not pub.is_symlink() and status['status'] == ('sealed' if recovering else 'complete')
            and status['manifest'] == digest(pub/'manifest.json'), 'Batch is not sealed')
    cases = list(matrix(batch))
    allowed = {'statistics.json', 'resolved_config.json', 'paired_per_image.csv',
               'SUMMARY.txt', 'records.json', 'card.md'}
    allowed.update(p for c in cases for p in pngs(c))
    manifest = read(pub/'manifest.json')
    require(set(manifest) == allowed, 'Unexpected or missing product')
    for name in allowed:
        path = pub/name
        require(not path.is_symlink() and not path.parent.is_symlink() and path.is_file()
                and path.stat().st_size > 0 and digest(path) == manifest[name], 'Unsealed file: '+name)
    config, stats = read(pub/'resolved_config.json'), read(pub/'statistics.json')
    require(status['protocol'] == stats['protocol'] == identity(config) and config['cases'] == cases
            and config['code']['commit'] == stats['pin'] == pin and stats['status'] == 'complete'
            and config['card_sha256'] == digest(pub/'card.md') == digest(CARD)
            and stats['actual'] == totals(cases), 'Product provenance failed')
    records = read(pub/'records.json')
    require(set(records) == {c['key'] for c in cases}, 'Unexpected case set')
    rows = [records[c['key']] for c in cases]
    require(complete(rows, cases, status['protocol'], config.get('measurements'))['cells'] == stats['cells']
            and billed(rows) == stats['actual'], 'Statistics or observed work changed')
    require(center_evidence(root, config, rows) == stats['center'], 'P0 evidence changed')
    with (pub/'paired_per_image.csv').open(newline='') as f:
        table = list(csv.DictReader(f))
    require(len(table) == len(rows), 'CSV count differs')
    for row, cols in zip(rows, table):
        expected = flatten(row)
        require(set(expected) <= cols.keys() and all(
            value == ('' if expected.get(key) is None else str(expected[key]))
            for key, value in cols.items()), 'CSV content differs')
    return {**manifest, 'manifest.json':status['manifest']}


def environment(port):
    env = {k:v for k,v in os.environ.items() if not k.lower().endswith('_proxy')
           and not k.startswith('GIT_')}
    env.update(GIT_TERMINAL_PROMPT='0', GIT_CONFIG_COUNT='4', GIT_CONFIG_KEY_0='http.proxy',
               GIT_CONFIG_VALUE_0='', GIT_CONFIG_KEY_1='http.version', GIT_CONFIG_VALUE_1='HTTP/1.1',
               GIT_CONFIG_KEY_2='http.'+TLS+'.proxy', GIT_CONFIG_VALUE_2='',
               GIT_CONFIG_KEY_3='http.'+TLS+'.version', GIT_CONFIG_VALUE_3='HTTP/1.1')
    if port:
        env['GIT_SSH_COMMAND'] = ('ssh -o BatchMode=yes -o ProxyCommand=none -o ProxyJump=none -o ConnectTimeout=10 -p '+str(port)
                                  + (' -o HostName=ssh.github.com' if port == 443 else ''))
    return env


class TransportError(RuntimeError):
    pass


class Git:
    def __init__(self, directory, port):
        self.cwd = directory
        self.env = environment(port)

    def __call__(self, *args, data=None):
        try:
            result = subprocess.run(['git', '-c', 'core.hooksPath=/dev/null', *args],
                cwd=self.cwd, env=self.env, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=180, check=False)
        except subprocess.TimeoutExpired:
            raise TransportError(args[0]+' timed out') from None
        if result.returncode:
            # Never print credential helpers, remote URLs or proxy diagnostics.
            reason = 'non-fast-forward' if any(x in result.stderr for x in (
                b'non-fast-forward', b'fetch first', b'cannot lock ref')) else 'exit '+str(result.returncode)
            raise TransportError(args[0]+' '+reason)
        return result.stdout.decode().strip()


def attempt(git, url, prefix, files):
    git('init', '--bare', '--quiet')
    def refresh():
        git('fetch', '--quiet', '--no-tags', '--depth=1', '--filter=blob:none', url, REF)
        return git('rev-parse', 'FETCH_HEAD')

    def check(tip):
        listing = git('ls-tree', '-r', tip, '--', prefix)
        expected = {prefix+'/'+k:v for k,v in blobs.items()}
        if not listing:
            return False
        actual = {}
        for line in listing.splitlines():
            obj, path = line.split('\t', 1)
            mode, kind, sha = obj.split()
            require((mode, kind) == ('100644', 'blob'), 'Unsafe remote object')
            actual[path] = sha
        require(actual == expected, 'Remote run ID already occupied by other content')
        return True

    base = refresh()
    blobs = {path:git('hash-object', '-w', '--stdin', data=body) for path, body in files.items()}
    if check(base):
        return base
    parts = prefix.split('/')
    for i in range(1, len(parts)):
        old = git('ls-tree', base, '--', '/'.join(parts[:i]))
        require(not old or old.startswith('040000 tree '), 'Remote ancestor collision')
    git('read-tree', base)
    index = ''.join(f'100644 {blob}\t{prefix}/{path}\n' for path, blob in sorted(blobs.items()))
    git('update-index', '--index-info', data=index.encode())
    tree = git('write-tree')
    changed = git('diff-tree', '--no-renames', '--name-status', '-r', base, tree)
    require(set(changed.splitlines()) == {'A\t'+prefix+'/'+p for p in blobs}, 'Unexpected Git delta')
    commit = git('-c', 'user.name=A173 results', '-c', 'user.email=a173@localhost',
                 'commit-tree', tree, '-p', base, '-m', 'Archive '+prefix)
    # An ordinary fast-forward push rejects a racing writer. Never force/reset.
    git('push', '--quiet', url, commit+':'+REF)
    tip = refresh()
    if not check(tip):
        raise TransportError('Remote verification failed')
    return tip


def publish(root, batch, pin, git_factory=Git, wait=time.sleep):
    require(re.fullmatch(r'[A-Za-z0-9_-]{8,80}', root.name), 'Unsafe run ID')
    products = verified(root, batch, pin)
    # The complete case set and the seal are local. Transfer only report products.
    selected = {'paired_per_image.csv','statistics.json','SUMMARY.txt'}
    selected.update('representative/'+c['key']+'_'+arm+'.png' for c in matrix(batch)
                    if c['representative'] for arm in c['arms'])
    files = {path:(root/'publish'/path).read_bytes() for path in products if path in selected}
    from hashlib import sha256
    require(all(sha256(body).hexdigest() == products[k] for k, body in files.items()),
            'Product changed during transfer')
    prefix = f'synced_results/diag_a173_thesis20/{root.name}'
    log = []
    for retry in range(2):
        for name, url, port in ROUTES:
            try:
                with tempfile.TemporaryDirectory(prefix='a173-sync-') as directory:
                    tip = attempt(git_factory(directory, port), url, prefix, files)
                save(root/'sync.json', dict(status='verified', path=prefix, route=name, tip=tip, prior=log))
                print('A173 sync verified', prefix, tip, flush=True)
                return
            except TransportError as e:
                log.append(dict(route=name, error=str(e)))
                save(root/'sync.json', dict(status='pending', attempts=log))
                print('A173 sync', name, str(e), flush=True)
        if not retry:
            wait(2)
    raise TransportError('Result sync failed. Sealed local batch preserved.')
