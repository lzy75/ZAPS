"""Commit a case only after all its arms pass. Re-verify on resume and export."""
import csv
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from time import monotonic, time
from .plan import (BUDGETS, CARD, METRICS, budget, digest, identity, matrix,
                   require, sigma_used, totals)
from .stats import summarize
from . import accounting, link
from .link import evidence as center_evidence


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)


def check_counts(c, f, v, b):
    require(c['forwards'] == c['forward_attempts'] == f and
            c['optimizer_backward_completed'] == c['optimizer_backward_attempts'] == b and
            c.get('input_vjp_attempts', 0) == c.get('input_vjp_completed', 0) == v
            and c.get('input_jvp_attempts', 0) == 0,
            'Attempted/actual work differs from plan')


def validate(row, case, fingerprint):
    require(row['status'] == 'complete' and row['case'] == case and row['protocol'] == fingerprint,
            'Case identity mismatch')
    require(row['pairing'] and set(row['arms']) == set(case['arms']), 'Missing arm or pairing')
    obs = row['observation']
    require(valid_hash(obs['y']['sha256']) and valid_hash(obs['standard_noise']['sha256'])
            and obs['effective_measurements'] > 0 and abs(obs['observed_noise_rms']/case['sigma']-1) <= .04,
            'Measurement gate failed')
    if case['task'] == 'inpainting':
        require(valid_hash(obs['mask']['sha256']), 'Missing mask')
    else:
        require(obs['mask'] is None, 'Unexpected mask')
    if 'historical_y' in obs:
        require(all(obs[k] == case[k] for k in ('measurement_protocol','key','image_sha256',
                   'seed','measurement_seed','sigma')) and valid_hash(obs['truth_sha256']) and
                (case['dataset'] != 'imagenet' or obs['generation_device'] == 'cpu'),
                'Observation metadata does not match the frozen case')
        s = obs['streams']
        require(s['compared'] > 0 and valid_hash(s['initial_sha256']) and valid_hash(s['noise_sha256'])
                and s['initial_sha256'] != s['noise_sha256'], 'Random stream record missing or coupled')
    f, v, b = BUDGETS[case['host']]
    if b:
        check_counts(row['prefix']['counts'], 270, 0, 9)
        require(row['prefix']['seconds'] > 0 and
                all(row['pairing']['suffix_rng_by_arm'][arm]['matched'] for arm in case['arms']),
                'Broken prefix or arm RNG')
    else:
        require(row['pairing']['entry'], 'Missing native entry RNG')
    for arm, item in row['arms'].items():
        require(item['pairing_sha256'] == identity(row['pairing']) and
                item['observation_sha256'] == obs['y']['sha256'], 'Observation or state drift')
        require(all(math.isfinite(item[k]) for k in (*METRICS, 'physical_rmse', 'seconds'))
                and item['physical_rmse'] >= 0 and item['seconds'] > 0, 'Invalid measurement')
        require(item['sigma_hat'] == sigma_used(arm, case['sigma'], row['mad']), 'Wrong assumed sigma')
        check_counts(item['counts'], 30 if b else f, v, 1 if b else 0)
        if b:
            require(abs(item['seconds']-row['prefix']['seconds']-item['suffix_seconds']) < 1e-6,
                    'Suffix clock mismatch')
    identity(row)  # Reject NaN in nested ledgers as well.


def pngs(case):
    if case['representative']:
        for tag in ['GT', 'OBS', *case['arms']]:
            yield 'representative/'+case['key']+'_'+tag+'.png'


def artifacts(case):
    names = ['observation.pt', 'run.json', 'load.json', *pngs(case)]
    if case['host'] == 'zaps':
        names.append('prefix.pt')
    for arm in case['arms']:
        names.extend([arm+'.pt', arm+'_trace.json'])
    return names


def get_case(root, case, fingerprint, execute, check=None):
    path = root/'cases'/case['key']
    path.mkdir(parents=True, exist_ok=True)
    marker = path/'completed.json'
    if not marker.exists():
        folder = Path(tempfile.mkdtemp(prefix='attempt-', dir=path))
        started = monotonic()
        try:
            row = execute(case, folder)
            row['case_wall_seconds'] = monotonic()-started
            row.update(case=case, protocol=fingerprint, attempt=folder.name)
            validate(row, case, fingerprint)
            if check:
                check(row)
            row['artifacts'] = {k: digest(folder/k) for k in artifacts(case)}
            save(folder/'paired.json', row)
            save(marker, dict(attempt=folder.name, sha256=digest(folder/'paired.json')))
        except BaseException as e:
            cost = accounting.snapshot(folder)
            cost.update(elapsed_seconds=monotonic()-started, lower_bound=True)
            save(folder/'failure.json', dict(case=case, error=repr(e), cost=cost))
            raise
    pointer = read(marker)
    require(re.fullmatch('attempt-[A-Za-z0-9_-]+', pointer['attempt']), 'Bad attempt reference')
    folder = path/pointer['attempt']
    require(not folder.is_symlink() and pointer['sha256'] == digest(folder/'paired.json'),
            'Corrupt completed record')
    row = read(folder/'paired.json')
    validate(row, case, fingerprint)
    require(row['attempt'] == folder.name and
            row['artifacts'] == {k: digest(folder/k) for k in artifacts(case)}, 'Artifact drift')
    return row


def flatten(row):
    c, obs = row['case'], row['observation']
    data = {k:v for k,v in c.items() if k not in ('arms', 'representative')}
    data.update(protocol_sha256=row['protocol'], source='local:records.json#'+c['key'],
                observation_sha256=obs['y']['sha256'], mask_sha256=(obs['mask'] or {}).get('sha256'),
                standard_noise_sha256=obs['standard_noise']['sha256'], effective_M=obs['effective_measurements'],
                generation_device=obs.get('generation_device'),
                input_tensor_sha256=obs.get('truth_sha256'), blur_kernel_sha256=obs.get('kernel_sha256'),
                historical_encoding=(obs.get('historical_y') or {}).get('encoding'),
                historical_lines=json.dumps((obs.get('historical_y') or {}).get('lines',{}),sort_keys=True),
                historical_y=(obs.get('historical_y') or {}).get('status'),
                historical_sha256=(obs.get('historical_y') or {}).get('sha256'),
                measurement_stream=(obs.get('streams') or {}).get('noise_sha256'),
                initial_stream=(obs.get('streams') or {}).get('initial_sha256'),
                stream_length=(obs.get('streams') or {}).get('compared'),
                order=','.join(c['arms']), timing_status=row['timing_status'],
                prefix_seconds=(row['prefix'] or {}).get('seconds'), **budget(c))
    for name in sorted(row['arms']):
        item = row['arms'][name]
        data[name+'_zero_weight_fraction'] = (item.get('work') or {}).get('zero_weight_fraction')
        for k in (*METRICS, 'physical_rmse', 'seconds', 'sigma_hat', 'updates'):
            data[name+'_'+k] = item[k]
    return data


def complete(rows, cases, fingerprint, seals=None):
    require([r['case'] for r in rows] == cases, 'Missing, extra or reordered cases')
    noise, seen, levels = {}, set(), {}
    for r, c in zip(rows, cases):
        validate(r, c, fingerprint)
        if seals is not None:
            require(identity({k:v for k,v in r['observation'].items() if k != 'streams'})
                    == seals[c['key']], 'Preflight observation changed: '+c['key'])
        link.compare(r, None, levels)
        key = c['dataset'], c['task'], c['image_id']
        sha = r['observation']['standard_noise']['sha256']
        require(noise.setdefault(key, sha) == sha, 'Noise draw changed across levels')
        y = (c['cell'], r['observation']['y']['sha256'])
        require(y not in seen, 'Duplicate observation within cell')
        seen.add(y)
    return summarize(rows)


def export(root, cases, rows, config, elapsed):
    fingerprint = identity(config)
    report = complete(rows, cases, fingerprint, config.get('measurements'))
    actual = accounting.billed(rows)
    require(actual == totals(cases), 'Observed work differs from planned budget')
    report.update(status='complete', pin=config['code']['commit'], protocol=fingerprint,
                  actual=actual, costs=accounting.aggregate(root, rows),
                  common={k:config[k] for k in ('code','card_sha256','manifest_sha256','versions',
                          'device','precision','dependency','evidence','history_sha256',
                          'history_sources','blur_policy_sha256') if k in config},
                  wall_seconds_through_sampling_last_attempt=elapsed,
                  prior_failures=len(list((root/'failures').glob('*.json'))),
                  center=center_evidence(root, config, rows))
    staging = Path(tempfile.mkdtemp(dir=root, prefix='assembly-'))
    save(staging/'statistics.json', report)
    save(staging/'resolved_config.json', config)
    save(staging/'records.json', {r['case']['key']:r for r in rows})
    shutil.copyfile(CARD, staging/'card.md')
    (staging/'representative').mkdir()
    for r in rows:
        for name in pngs(r['case']):
            path = root/'cases'/r['case']['key']/r['attempt']/name
            shutil.copyfile(path, staging/name)
            require(digest(staging/name) == r['artifacts'][name], 'Gallery changed')
    data = [flatten(r) for r in rows]
    with (staging/'paired_per_image.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in data for k in row)))
        writer.writeheader()
        writer.writerows(data)
    text = [f"A173 {cases[0]['batch']} complete | {len(rows)} cases | {report['pin']}",
            str(report['actual']), 'Reused panel. Exploratory only. Time ratio is paired median.',
            'Retry work (lower bound): '+str(report['costs']['retry_counts_lower_bound']),
            'Success sampling/evaluation s: '+str((report['costs']['success_sampling_seconds'],
                                                   report['costs']['success_evaluation_seconds']))]
    if report['center']:
        text.append('P0 center: '+report['center']['status'])
    for key, group in report['cells'].items():
        text.append(key+' n=20 timing='+str(group['timing_status']))
        if not group['timing_qualified']:
            text.append('Shared/unknown timing: descriptive only. No stable gain claim.')
        for arm, m in sorted(group['means'].items()):
            text.append(f"  {arm} PSNR/SSIM/LPIPS {m['psnr']:.5f}/{m['ssim']:.6f}/{m['lpips']:.6f}"
                        f"  RMSE={m['physical_rmse']:.5f} mean_s={m['seconds']:.2f}")
        for name, item in group['comparisons'].items():
            p = item['psnr']
            text.append(f"  {name} dPSNR={p['mean']:+.6f} wins={p['wins']}/20"
                        f" dSSIM={item['ssim']['mean']:+.6f} dLPIPS={item['lpips']['mean']:+.6f}"
                        f" pHolm={item['psnr_test']['p_holm']:.6g} x{item['median_time_ratio']:.3f}"
                        f" numeric_only={item['joint_screen']} qualified={item['qualified_screen']}")
    (staging/'SUMMARY.txt').write_text('\n'.join(text)+'\n')
    save(staging/'manifest.json', {p.relative_to(staging).as_posix():digest(p)
                                   for p in staging.rglob('*') if p.is_file()})
    save(root/'status.json', dict(status='sealed', cases=len(rows), protocol=fingerprint,
                                  manifest=digest(staging/'manifest.json')))
    staging.rename(root/'publish')


def run(root, batch, production):
    start, started = monotonic(), time()
    cases = list(matrix(batch))
    active, rows = 'asset qualification', []
    state = root/'status.json'
    require(not (root/'publish').exists(), 'Already exported, use sync-only')
    try:
        save(state, dict(status='qualifying', batch=batch))
        if batch == 'P0':
            link.reject_late_center(root)
        cfg = root/'resolved_config.json'
        pin = getattr(production,'pin',None)
        if pin is None and (root/'identity.json').exists():
            pin = read(root/'identity.json')['pin']
        parent = link.parent(root, batch, pin)
        prior = read(cfg) if cfg.exists() else None
        if prior is not None:
            require(prior['dependency'] == link.mode(parent), 'P0 identity or mode changed')
        config = production.qualify(cases)
        config['dependency'] = link.mode(parent)
        link.compatible(config, cases, parent)
        if prior is not None:
            if hasattr(production, 'prepare'):
                config['measurements'] = prior['measurements']
            require(config == prior, 'Protocol changed on resume')
        fingerprint = identity(config)
        # Check all existing files and cross-batch links before the first new case.
        ready, levels = {}, {}
        for c in cases:
            if (root/'cases'/c['key']/'completed.json').exists():
                row = get_case(root, c, fingerprint, None)
                link.compare(row, parent, levels)
                ready[c['key']] = row
        if hasattr(production, 'prepare'):
            active = 'measurement qualification'
            config['measurements'] = production.prepare(cases, config, parent, ready)
            require(prior is None or config == prior, 'Measurement manifest changed')
            fingerprint = identity(config)
        if prior is None:
            save(cfg, config)
        for case in cases:
            active = case['key']
            save(state, dict(status='running', active=active, completed=len(rows)))
            if active in ready:
                rows.append(ready[active])
            else:
                if hasattr(production, 'set_references'):
                    production.set_references(case, parent, levels)
                rows.append(get_case(root, case, fingerprint, production,
                                     lambda row: link.compare(row, parent, levels)))
            print('A173', len(rows), '/', len(cases), active, flush=True)
        active = 'completeness'
        export(root, cases, rows, config, monotonic()-start)
        save(state, dict(status='complete', cases=len(rows), protocol=fingerprint,
                         started_unix=started, finished_unix=time(), seconds=monotonic()-start,
                         manifest=digest(root/'publish/manifest.json')))
    except BaseException as e:
        failure = dict(status='failed', active=active, completed=len(rows), error=repr(e),
                       seconds=monotonic()-start)
        save(state, failure)
        save(root/'failures'/(str(start)+'.json'), failure)
        raise
