"""Case transactions use A173's attempt/marker format and local immutable export."""
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
from time import monotonic

from utils.a173 import records
from utils.a173.records import digest, identity, read, require, save
from . import report, reuse
from .plan import CARD, matrix


def table(rows):
    data = [report.flatten(row) for row in rows]
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, fieldnames=sorted(data[0]))
    writer.writeheader()
    writer.writerows(data)
    return output.getvalue().encode()


def export(root, rows, config, elapsed):
    billed, ledger = report.costs(root, rows)
    result = dict(**report.summarize(rows, config), status='complete', actual=billed, costs=ledger,
                  wall_through_sampling_last_attempt=elapsed, protocol=identity(config),
                  pin=config['code']['commit'], common={k:config[k] for k in
                    ('code','card_sha256','manifest_sha256','versions','device','precision',
                     'parent_pin','metrics','history_sha256','strategy','alpha_clock','controllers',
                     'kernel','checkpoints','model_library','blur_policy_sha256') if k in config})
    stage = Path(tempfile.mkdtemp(prefix='assembly-', dir=root))
    save(stage/'resolved_config.json', config)
    save(stage/'records.json', {r['case']['key']:r for r in rows})
    save(stage/'statistics.json', result)
    (stage/'SUMMARY.txt').write_text(report.summary(read(stage/'statistics.json')))
    (stage/'paired_per_image.csv').write_bytes(table(rows))
    shutil.copyfile(CARD, stage/'card.md')
    (stage/'representative').mkdir()
    for row in rows:
        for name in records.pngs(row['case']):
            src = root/'cases'/row['case']['key']/row['attempt']/name
            shutil.copyfile(src, stage/name)
            require(digest(stage/name) == row['artifacts'][name], 'Representative image drift')
    save(stage/'manifest.json', {p.relative_to(stage).as_posix():digest(p)
                                  for p in stage.rglob('*') if p.is_file()})
    state = dict(status='sealed', protocol=identity(config), manifest=digest(stage/'manifest.json'))
    save(root/'status.json', state)
    stage.rename(root/'publish')
    save(root/'status.json', dict(state, status='complete'))


def verified(root, pin):
    pub = root/'publish'
    state = read(root/'status.json')
    require(not pub.is_symlink() and state['status'] in ('complete','sealed') and
            state['manifest'] == digest(pub/'manifest.json'), 'Unsealed run')
    manifest = read(pub/'manifest.json')
    cases = matrix()
    expected = {'paired_per_image.csv','statistics.json','SUMMARY.txt',
                'records.json','resolved_config.json','card.md'}
    expected.update(name for case in cases for name in records.pngs(case))
    require(set(manifest) == expected, 'Unexpected manifest')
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
    active = 'admission'
    try:
        save(state, dict(status='qualifying'))
        prior = read(cfg) if cfg.exists() else None
        # Canonical JSON types are also the comparison domain on resume.
        config = json.loads(json.dumps(production.qualify(cases), allow_nan=False))
        if prior:
            config['measurements'] = prior['measurements']
            require(config==prior, 'Attempt protocol drift')
        ready = {}
        for c in cases:
            if (root/'cases'/c['key']/'completed.json').exists():
                require(prior is not None, 'Missing resume config')
                ready[c['key']] = records.get_case(root,c,identity(config),None)
        active = 'measurement qualification'
        config['measurements'] = production.prepare(cases, config, None, ready)
        require(prior is None or config==prior, 'Measurement protocol changed')
        if prior is None:
            save(cfg, config)
        fingerprint = identity(config)
        for c in cases:
            active = c['key']
            save(state, dict(status='running', active=active, completed=len(rows)))
            production.cold_reason = None
            if active in ready:
                row = ready[active]
            else:
                try:
                    row = records.get_case(root,c,fingerprint,production)
                except reuse.RejectPrefix as exc:
                    # Never silently retry a cold mismatch or an unrelated solver failure.
                    if not getattr(exc, 'warm', False):
                        raise
                    production.cold_reason = str(exc)
                    row = records.get_case(root,c,fingerprint,production)
            rows.append(row)
            print('A174',len(rows),'/',len(cases),active,row['source']['path'],
                  'wall_s=%.3f'%row['case_wall_seconds'],row['source']['reason'],flush=True)
        active = 'seal'
        export(root, rows, config, monotonic()-start)
    except BaseException as exc:
        failure = dict(status='failed', completed=len(rows), active=active, error=repr(exc),
                       elapsed=monotonic()-start)
        if not (root/'publish').exists():
            save(state, failure)
        save(root/'failures'/(str(start)+'.json'), failure)
        raise
