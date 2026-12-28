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
            c.get('input_vjp_attempts', 0) == v and c.get('input_jvp_attempts', 0) == 0,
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


def get_case(root, case, fingerprint, execute):
    path = root/'cases'/case['key']
    path.mkdir(parents=True, exist_ok=True)
    marker = path/'completed.json'
    if not marker.exists():
        folder = Path(tempfile.mkdtemp(prefix='attempt-', dir=path))
        try:
            row = execute(case, folder)
            row.update(case=case, protocol=fingerprint, attempt=folder.name)
            validate(row, case, fingerprint)
            row['artifacts'] = {k: digest(folder/k) for k in artifacts(case)}
            save(folder/'paired.json', row)
            save(marker, dict(attempt=folder.name, sha256=digest(folder/'paired.json')))
        except BaseException as e:
            save(folder/'failure.json', dict(case=case, error=repr(e)))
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
    data.update(protocol_sha256=row['protocol'], source='records.json#'+c['key'],
                observation_sha256=obs['y']['sha256'], mask_sha256=(obs['mask'] or {}).get('sha256'),
                standard_noise_sha256=obs['standard_noise']['sha256'], effective_M=obs['effective_measurements'],
                order=','.join(c['arms']), timing_status=row['timing_status'],
                prefix_seconds=(row['prefix'] or {}).get('seconds'), **budget(c))
    for name in sorted(row['arms']):
        item = row['arms'][name]
        data[name+'_zero_weight_fraction'] = (item.get('work') or {}).get('zero_weight_fraction')
        for k in (*METRICS, 'physical_rmse', 'seconds', 'sigma_hat', 'updates'):
            data[name+'_'+k] = item[k]
    return data


def complete(rows, cases, fingerprint):
    require([r['case'] for r in rows] == cases, 'Missing, extra or reordered cases')
    noise, seen = {}, set()
    for r, c in zip(rows, cases):
        validate(r, c, fingerprint)
        key = c['dataset'], c['task'], c['image_id']
        sha = r['observation']['standard_noise']['sha256']
        require(noise.setdefault(key, sha) == sha, 'Noise draw changed across levels')
        y = (c['cell'], r['observation']['y']['sha256'])
        require(y not in seen, 'Duplicate observation within cell')
        seen.add(y)
    return summarize(rows)


def center_evidence(root, config, rows):
    """Only reference P0 in this run. Never substitute a different pin or cohort."""
    batch = rows[0]['case']['batch']
    if batch not in ('P2','P3'):
        return None
    from .sync import verified
    center = root.parent/(root.parent.name+'-P0')
    if not center.exists():
        return dict(status='standalone', reason='P0 unavailable in this run')
    manifest = verified(center, 'P0', config['code']['commit'])
    pub = center/'publish'
    baseline = read(pub/'resolved_config.json')
    for k in ('card_sha256','manifest_sha256','model_library','kernel','metrics',
              'versions','device','precision','code'):
        require(config[k] == baseline[k], 'P0 protocol differs: '+k)
    dataset = rows[0]['case']['dataset']
    require(config['checkpoints'][dataset] == baseline['checkpoints'][dataset], 'P0 weights differ')
    records = read(pub/'records.json')
    pointers, errors = {}, {}
    for row in rows:
        c = row['case']
        group = dataset+'_zaps_'+c['task']+'_n050'
        key = group+'_'+c['image_id']
        ref = records[key]
        image = dataset+'_'+c['image_id']
        require(baseline['assets'][image] == config['assets'][image] and
                baseline['controllers'][group] == config['controllers'][c['cell']] and
                all(ref['case'][k] == c[k] for k in ('image_sha256','seed','measurement_seed','task')) and
                ref['observation']['standard_noise'] == row['observation']['standard_noise'],
                'Noise comparison drift: '+key)
        if batch == 'P2':
            require(ref['observation']['y'] != row['observation']['y'], 'Reused y across true sigmas')
        else:
            require(all(ref['observation'][k] == row['observation'][k] for k in ('y','mask')) and
                    all(ref['pairing'][k] == row['pairing'][k] for k in
                        ('entry_cpu_rng','entry_cuda_rng','initial_noise','final_cpu_rng','final_cuda_rng')),
                    'P0/P3 observation or RNG drift: '+key)
            errors[key] = max(abs(row['arms'][a][metric]-ref['arms'][a][metric])
                              for a in ('K0','K1') for metric in METRICS)
            require(errors[key] <= 2e-5, 'P0/P3 shared control metric differs: '+key)
        pointers[c['key']] = 'records.json#'+key
    return dict(status='verified', source='synced_results/diag_a173_thesis20/'+center.name,
                records_sha256=manifest['records.json'], pointers=pointers, max_abs_metric_error=errors)


def export(root, cases, rows, config, elapsed):
    fingerprint = identity(config)
    report = complete(rows, cases, fingerprint)
    report.update(status='complete', pin=config['code']['commit'], protocol=fingerprint,
                  actual=totals(cases), wall_seconds_through_sampling_last_attempt=elapsed,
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
            str(report['actual']), 'Reused panel. Exploratory only. Time ratio is paired median.']
    if report['center']:
        text.append('P0 center: '+report['center']['status'])
    for key, group in report['cells'].items():
        text.append(key+' n=20')
        for arm, m in sorted(group['means'].items()):
            text.append(f"  {arm} PSNR/SSIM/LPIPS {m['psnr']:.5f}/{m['ssim']:.6f}/{m['lpips']:.6f}"
                        f"  RMSE={m['physical_rmse']:.5f} mean_s={m['seconds']:.2f}")
        for name, item in group['comparisons'].items():
            p = item['psnr']
            text.append(f"  {name} dPSNR={p['mean']:+.6f} wins={p['wins']}/20"
                        f" dSSIM={item['ssim']['mean']:+.6f} dLPIPS={item['lpips']['mean']:+.6f}"
                        f" pHolm={item['psnr_test']['p_holm']:.6g} x{item['median_time_ratio']:.3f}"
                        f" joint={item['joint_screen']}")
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
        config = production.qualify(cases)
        fingerprint = identity(config)
        cfg = root/'resolved_config.json'
        if cfg.exists():
            require(identity(read(cfg)) == fingerprint, 'Protocol changed on resume')
        else:
            save(cfg, config)
        for case in cases:
            active = case['key']
            save(state, dict(status='running', active=active, completed=len(rows)))
            rows.append(get_case(root, case, fingerprint, production))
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
