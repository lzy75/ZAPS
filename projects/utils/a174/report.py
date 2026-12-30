"""Frozen 10-pair decision rules, complete deltas, and diagnostic appendices."""
from collections import Counter
import json
from statistics import mean, median

from utils.a173 import accounting, records
from utils.a173.plan import METRICS, identity, require
from .plan import ARMS, CLEAR, TASKS
from .diagnostics import PROBES, probe

CONTRASTS = (('K1','K0'), ('B','K0'), ('B','K1'))
QUALITY = (*METRICS, 'physical_rmse')


def qualified(row):
    return row['timing_status'] == CLEAR and row['source']['clock_ok']


def costs(root, rows):
    actual = []
    for row in rows:
        route = row['source']['path']
        require(route in ('cold','prefix','controls'), 'Unknown reuse path')
        actual.append(dict(row, prefix=row['prefix'] if route=='cold' else None,
                           arms={k:v for k,v in row['arms'].items() if route!='controls' or k=='B'}))
    ledger = accounting.aggregate(root, actual)
    billed = accounting.billed(actual)
    billed['equivalent_F'] = 300*len(ARMS)*len(rows)
    require(billed['actual_F'] == sum(dict(controls=30,prefix=90,cold=360)[r['source']['path']]
            for r in rows) == billed['optimizer_B']*30 and billed['input_VJP']==billed['input_JVP']==0,
            'Work differs from actual paths')
    ledger.update(diagnostic_seconds=sum(r['audit'].get('seconds',0.) for r in rows),
                  routes=dict(Counter(r['source']['path'] for r in rows)))
    return billed, ledger


def flatten(row):
    fields = records.flatten(row)
    route = row['source']['path']
    f = dict(controls=30, prefix=90, cold=360)[route]
    fields.update(experiment='A174', parent_protocol=fields.pop('batch'), actual_F=f, optimizer_B=f//30,
                  reuse=route, reuse_reason=row['source']['reason'], timing_qualified=qualified(row),
                  parent_attempt=row['source'].get('attempt'), parent_manifest=row['source'].get('manifest'),
                  prefix_sha256=row['pairing']['prefix_artifact'], pairing_sha256=identity(row['pairing']))
    for arm in ARMS:
        fields[arm+'_suffix_seconds'] = row['arms'][arm]['suffix_seconds']
    for a,b in CONTRASTS:
        for m in QUALITY:
            fields[f'{a}-{b}_{m}'] = row['arms'][a][m]-row['arms'][b][m]
        for m in ('seconds','suffix_seconds'):
            fields[f'{a}_over_{b}_{m}'] = row['arms'][a][m]/row['arms'][b][m]
    return fields


def comparison(rows, a, b):
    result = {}
    for metric in QUALITY:
        delta = [r['arms'][a][metric]-r['arms'][b][metric] for r in rows]
        lower = metric in ('lpips','physical_rmse')
        worst = (max if lower else min)(delta)
        wins = sum(d < 0 if lower else d > 0 for d in delta)
        ties = delta.count(0)
        result[metric] = dict(mean=mean(delta), median=median(delta), delta=delta,
            wins=wins, ties=ties, losses=len(delta)-wins-ties,
            worst=worst, worst_image=rows[delta.index(worst)]['case']['image_id'])
    for m in ('seconds','suffix_seconds'):
        result['median_ratio_'+m] = median(r['arms'][a][m]/r['arms'][b][m] for r in rows)
    return result


def screen(task, rows):
    require([r['case']['image_id'] for r in rows] == [f'{i:05}' for i in range(10)] and
            len({r['observation']['y']['sha256'] for r in rows}) == 10, 'Incomplete paired cell')
    means = {a:{k:mean(r['arms'][a][k] for r in rows) for k in (*QUALITY,'seconds','suffix_seconds')}
             for a in ARMS}
    pairs = {a+'-'+b:comparison(rows,a,b) for a,b in CONTRASTS}
    qualified_times = all(map(qualified, rows))
    b = pairs['B-K0']
    psnr, ssim, lpips = [b[k]['mean'] for k in METRICS]
    if task == 'super_resolution':
        gates = dict(psnr=psnr >= .10, wins=b['psnr']['wins'] >= 7, ssim=ssim >= 0, lpips=lpips <= 0)
    else:
        gain = pairs['K1-K0']['psnr']['mean']
        gates = dict(positive_control_gain=gain>0, retention=psnr>=.8*gain, ssim=ssim>0, lpips=lpips<0,
                     timing=qualified_times and pairs['B-K1']['median_ratio_seconds']<=1.20)
    return dict(n=10, means=means, comparisons=pairs, timing_qualified=qualified_times,
                timing_status=dict(Counter(r['timing_status'] for r in rows)), gates=gates,
                passed=all(gates.values()))


def summarize(rows, config):
    require([r['case'] for r in rows] == config['cases'], 'Missing or reordered cases')
    methods, diagnostics, routes, cg = {}, {}, {}, {}
    for r in rows:
        c = r['case']
        key = c['key']
        records.validate(r, c, identity(config))
        require(identity({k:v for k,v in r['observation'].items() if k!='streams'}) ==
                config['measurements'][key], 'Changed preflight observation')
        require(r['pairing']['prefix_artifact'] == r['artifacts']['prefix.pt'] and
                set(r['pairing']['first_gram_by_arm']) == {'K0','K1'} and
                all(v['status']=='passed' for v in r['pairing']['first_gram_by_arm'].values()) and
                (r['source']['path']=='cold' or r['pairing']['p0_first_gram']), 'Invalid prefix/Gram evidence')
        if probe(c):
            audit = diagnostics[key] = r['audit']
            require(tuple(d['t'] for d in audit['directions']) == PROBES and
                    set(audit['terminal']) == {'K0','K1'}, 'Missing supplement')
        cg[key] = r['arms']['B']['work']
        methods[key] = dict(prefix=r['prefix']['counts'], **{k:v['counts'] for k,v in r['arms'].items()})
        routes[key] = r['source']
    cells = {t:screen(t,[r for r in rows if r['case']['task']==t]) for t in TASKS}
    return dict(cells=cells, screen_passed=all(v['passed'] for v in cells.values()), paths=routes,
                counts_including_parent=methods, B=cg, diagnostics=diagnostics)


def summary(report):
    lines = ['A174 complete | ImageNet development only | '+report['pin'],
             'Actual new successful work '+str(report['actual'])+' | '+str(report['costs']['routes']),
             'Failed/interrupted lower bound '+str(report['costs']['retry_counts_lower_bound']),
             'Success seconds sampling/evaluation/diagnostics '+str(tuple(report['costs'][k] for k in
                ('success_sampling_seconds','success_evaluation_seconds','diagnostic_seconds'))),
             'Paired seconds = common prefix + suffix. Unknown/shared or unmatched clocks descriptive only.']
    for task,cell in report['cells'].items():
        lines.append(f"{task} n=10 sigma=.05 timing_qualified={cell['timing_qualified']} {cell['timing_status']}")
        for a in ARMS:
            v = cell['means'][a]
            lines.append(f"  {a} PSNR={v['psnr']:.6f} SSIM={v['ssim']:.7f} LPIPS={v['lpips']:.7f}"
                         f" RMSE={v['physical_rmse']:.6f} mean_s={v['seconds']:.4f} suffix_s={v['suffix_seconds']:.4f}")
        for name, item in cell['comparisons'].items():
            lines.append(f"  {name} paired median time ratio={item['median_ratio_seconds']:.5f}"
                         f" suffix ratio={item['median_ratio_suffix_seconds']:.5f}")
            for m in QUALITY:
                p = item[m]
                lines.append(f"    {m} mean={p['mean']:+.7f} W/L/T={p['wins']}/{p['losses']}/{p['ties']}"
                             f" worst={p['worst_image']} {p['worst']:+.7f}")
        lines.append('  Gates '+str(cell['gates'])+' pass='+str(cell['passed']))
    lines.append('Joint screen pass='+str(report['screen_passed']))
    lines.append('Per-image paths and CG2 (budget_exhausted does not imply convergence)')
    for key, route in report['paths'].items():
        v = report['B'][key]
        lines.append(f"{key} {route['path']} {route['reason']} mean J/J0={v['mean_J_ratio']:.6g}"
                     f" max normal residual={v['max_normal_relative']:.6g} {v['stops']}")
    lines.append('Appendix A | B states, same-state anchors and K1/A line audits. MAP scaled by sigma^2.')
    for key,audit in report['diagnostics'].items():
        for d in audit['directions']:
            lines.append(key+' '+json.dumps(d,sort_keys=True))
    lines.append('Appendix B | K0/K1 terminal errors. SR exact row/null. Motion rank unknown, '
                 '16-vector Ritz split at .05, weak is not certified null.')
    for key,audit in report['diagnostics'].items():
        for arm,d in audit['terminal'].items():
            lines.append(key+' '+arm+' '+json.dumps(d,sort_keys=True))
    return '\n'.join(lines)+'\n'
