"""Case transactions use A173's attempt/marker format and local immutable export."""
import csv
from collections import Counter
import io
import json
import re
from pathlib import Path
import tempfile
from time import monotonic

from utils.a173 import accounting, records
from utils.a173.records import digest, identity, read, require
from utils.diag_a152_dps_depth_confirmation import timing_status
from . import guard, report, reuse
from .guard import save
from .device import proven
from .plan import CARD, matrix


def completed(root, case, config, expected=None):
    """Strict read, never a call to a get-or-create API."""
    path = root/'cases'/case['key']
    guard.directory(path)
    marker = path/'completed.json'
    guard.regular(marker)
    pointer = read(marker)
    require(isinstance(pointer,dict) and set(pointer)=={'attempt','sha256'} and
            re.fullmatch('attempt-[A-Za-z0-9_-]+',pointer['attempt']), 'Invalid attempt')
    folder = path/pointer['attempt']
    return read_attempt(folder,case,config,pointer['sha256'],expected)


def read_attempt(folder,case,config,sha,expected=None):
    guard.inspect_tree(folder)
    paired = folder/'paired.json'
    require(sha==digest(paired), 'Damaged paired record')
    row = read(paired)
    records.validate(row,case,identity(config))
    require(row['attempt']==folder.name and (expected is None or expected==row),
            'Successful attempt or record changed')
    require(row['artifacts']=={k:digest(folder/k) for k in records.artifacts(case)},
            'Artifact drift: '+case['key'])
    require(row['artifacts']['prefix.pt']==row['pairing']['prefix_artifact'] and
            identity({k:v for k,v in row['observation'].items() if k!='streams'})==
            config['measurements'][case['key']], 'Prefix or observation drift')
    samples = read(folder/'load.json')
    require(proven(config) and isinstance(samples,list) and all(s['gpu_uuid']==config['device_binding']['uuid']
            for s in samples) and timing_status(samples)==row['timing_status'], 'Clock evidence drift')
    return row


def evidence(root, config, rows):
    guard.inspect_tree(root)
    require(proven(config) and read(root/'identity.json')==guard.identity(root,
            config['code']['commit'],config['device_binding']['requested'],digest(CARD)),
            'Run or GPU identity changed')
    require(read(root/'resolved_config.json')==config and [r['case'] for r in rows]==matrix(),
            'On-disk protocol or panel changed')
    for row in rows:
        completed(root,row['case'],config,row)


def new_case(root, case, config, production):
    path = root/'cases'/case['key']
    guard.inspect_tree(root)
    path.mkdir(parents=True,exist_ok=True)
    marker = path/'completed.json'
    require(not marker.exists(), 'Already completed')
    folder = Path(tempfile.mkdtemp(prefix='attempt-',dir=path))
    start = monotonic()
    row = None
    try:
        row = production(case,folder)
        row.update(case_wall_seconds=monotonic()-start,case=case,protocol=identity(config),
                   attempt=folder.name)
        records.validate(row,case,row['protocol'])
        guard.inspect_tree(folder)
        sha = save(folder/'paired.json',row)
        # Only the writer defines the expected bytes. Never bless what happens
        # to be on disk after the sampler returns.
        read_attempt(folder,case,config,sha)
        save(marker,dict(attempt=folder.name,sha256=sha))
    except BaseException as exc:
        cost = accounting.snapshot(folder)
        if row and not cost['counts']:
            # A damaged final journal must not erase known, paid sampler work.
            route = row['source']['path']
            phases = [v for k,v in row['arms'].items() if route!='controls' or k=='B']
            if route=='cold':
                phases.append(row['prefix'])
            counts = Counter()
            for item in phases:
                accounting.add_counts(counts,item['counts'])
            cost.update(counts=dict(counts),closed_sampling_seconds=sum(
                v.get('suffix_seconds',v['seconds']) for v in phases),
                closed_evaluation_seconds=sum(v.get('evaluation_seconds',0.) for v in phases))
        cost.update(elapsed_seconds=monotonic()-start, lower_bound=True)
        save(folder/'failure.json',dict(case=case,error=repr(exc),cost=cost))
        raise
    return completed(root,case,config)


def table(rows):
    data = [report.flatten(row) for row in rows]
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=sorted(data[0]))
    writer.writeheader()
    writer.writerows(data)
    return output.getvalue().encode()


def export(root, rows, config, elapsed):
    guard.inspect_tree(root)
    billed, ledger = report.costs(root, rows)
    result = dict(**report.summarize(rows, config), status='complete', actual=billed, costs=ledger,
                  wall_through_sampling_last_attempt=elapsed, protocol=identity(config),
                  pin=config['code']['commit'], common={k:config[k] for k in
                    ('code','card_sha256','manifest_sha256','versions','device','precision',
                     'parent_pin','metrics','history_sha256','strategy','alpha_clock','controllers','device_binding',
                     'kernel','checkpoints','model_library','blur_policy_sha256') if k in config})
    stage = Path(tempfile.mkdtemp(prefix='assembly-', dir=root))
    # Render from the canonical JSON order without trusting a disk read.
    result = json.loads(json.dumps(result,allow_nan=False,sort_keys=True))
    manifest = {
        'resolved_config.json':save(stage/'resolved_config.json', config),
        'records.json':save(stage/'records.json', {r['case']['key']:r for r in rows}),
        'statistics.json':save(stage/'statistics.json', result),
        'SUMMARY.txt':guard.store(stage/'SUMMARY.txt',report.summary(result).encode()),
        'paired_per_image.csv':guard.store(stage/'paired_per_image.csv',table(rows)),
        'card.md':guard.store(stage/'card.md',CARD.read_bytes())}
    (stage/'representative').mkdir()
    for row in rows:
        for name in records.pngs(row['case']):
            src = root/'cases'/row['case']['key']/row['attempt']/name
            manifest[name] = guard.store(stage/name,src.read_bytes())
            require(manifest[name]==row['artifacts'][name], 'Representative image drift')
    state = dict(status='sealed', protocol=identity(config), manifest=save(stage/'manifest.json',manifest))
    verify_publication(root,result['pin'],stage,state)
    save(root/'status.json', state)
    stage.rename(root/'publish')
    save(root/'status.json', dict(state, status='complete'))


def verified(root, pin):
    return verify_publication(root,pin,root/'publish',read(root/'status.json'))


def verify_publication(root,pin,pub,state):
    guard.inspect_tree(root)
    require(not pub.is_symlink() and state['status'] in ('complete','sealed') and
            state['manifest'] == digest(pub/'manifest.json'), 'Unsealed run')
    manifest = read(pub/'manifest.json')
    cases = matrix()
    expected = {'paired_per_image.csv','statistics.json','SUMMARY.txt',
                'records.json','resolved_config.json','card.md'}
    expected.update(name for case in cases for name in records.pngs(case))
    require(set(manifest)==expected and
            {p.relative_to(pub).as_posix() for p in pub.rglob('*')}==
            expected|{'manifest.json','representative'}, 'Unexpected manifest')
    for name, sha in manifest.items():
        file = pub/name
        require(file.is_file() and not file.is_symlink() and not file.parent.is_symlink() and
                file.stat().st_size and digest(file)==sha, 'Corrupt artifact '+name)
    config = read(pub/'resolved_config.json')
    result = read(pub/'statistics.json')
    require(config['cases']==cases and config['code']['commit']==pin==result['pin'] and
            config['card_sha256']==digest(CARD)==digest(pub/'card.md') and result['status']=='complete' and
            identity(config)==result['protocol']==state['protocol'], 'Study identity mismatch')
    saved = read(pub/'records.json')
    require(set(saved)=={c['key'] for c in cases}, 'Incomplete case set')
    rows = [saved[c['key']] for c in cases]
    evidence(root,config,rows)
    require(all(result[k]==v for k,v in report.summarize(rows,config).items()) and
            report.costs(root,rows)==(result['actual'],result['costs']) and
            (pub/'SUMMARY.txt').read_text()==report.summary(result) and
            (pub/'paired_per_image.csv').read_bytes()==table(rows), 'Sealed report changed')
    return manifest


def execute(root, production):
    start = monotonic()
    state, cfg = root/'status.json', root/'resolved_config.json'
    cases, rows = matrix(), []
    require(not (root/'publish').exists(), 'Sealed run cannot be modified')
    guard.inspect_tree(root)
    prior = guard.checkpoint(root)
    ready = {}
    if prior is not None:
        require(prior['cases']==cases and proven(prior), 'Invalid prior panel or device')
        for c in cases:
            if (root/'cases'/c['key']/'completed.json').exists():
                ready[c['key']] = completed(root,c,prior)
        rows = list(ready.values())
        # Include interrupted attempts with no failure record in the same cost
        # parser used at export. No work is launched on an unreadable ledger.
        report.costs(root,rows)
    production.preflight(prior)
    config = json.loads(json.dumps(production.qualify(cases), allow_nan=False))
    if prior is not None:
        config['measurements'] = prior['measurements']
        require(config==prior, 'Attempt protocol drift')
    config['measurements'] = production.prepare(cases, config, None, ready)
    require(prior is None or config==prior, 'Measurement protocol changed')
    for name,data in getattr(production,'admission',{}).items():
        save(root/name,data)
    if prior is None:
        save(cfg, config)
    protocol = identity(config)
    active = 'seal'
    try:
        for c in cases[len(rows):]:
            active = c['key']
            save(state,dict(status='running',active=active,completed=len(rows),protocol=protocol))
            production.cold_reason = None
            try:
                row = new_case(root,c,config,production)
            except reuse.RejectPrefix as exc:
                # Never silently retry a cold mismatch or an unrelated solver failure.
                if not getattr(exc, 'warm', False):
                    raise
                production.cold_reason = str(exc)
                row = new_case(root,c,config,production)
            rows.append(row)
            active = cases[len(rows)]['key'] if len(rows)<len(cases) else 'seal'
            print('A174',len(rows),'/',len(cases),c['key'],row['source']['path'],
                  'wall_s=%.3f'%row['case_wall_seconds'],row['source']['reason'],flush=True)
        active = 'seal'
        export(root, rows, config, monotonic()-start)
    except BaseException as exc:
        failure = dict(status='failed',completed=len(rows),active=active,protocol=protocol,error=repr(exc),
                       elapsed=monotonic()-start)
        if not (root/'publish').exists():
            save(state, failure)
        (root/'failures').mkdir(exist_ok=True)
        save(root/'failures'/(str(start)+'.json'), failure)
        raise
