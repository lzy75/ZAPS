"""Image-level effects. No unpaired, incomplete or between-task pooling."""
from collections import defaultdict
from itertools import groupby
from statistics import mean, median, stdev
import math

from .plan import METRICS, require


def signed_rank(deltas):
    """Exact two-sided sign enumeration conditional on nonzero absolute ranks.

    Doubled midranks preserve ties. The model assumes independent symmetric
    differences; ties are exact floating-point ties, without post hoc rounding.
    """
    data = sorted((abs(x), x > 0) for x in deltas if x != 0.)
    ways, before, positive = {0: 1}, 0, 0
    for _, group in groupby(data, key=lambda pair: pair[0]):
        members = list(group)
        rank2 = 2 * before + 1 + len(members)
        before += len(members)
        for _, plus in members:
            positive += rank2 * plus
            updated = ways.copy()
            for total, count in ways.items():
                updated[total+rank2] = updated.get(total+rank2, 0) + count
            ways = updated
    total = before*(before+1)
    extreme = sum(count for k, count in ways.items()
                  if abs(2*k-total) >= abs(2*positive-total))
    return dict(n_nonzero=before, zeros=len(deltas)-before,
                Wplus=positive/2, Wminus=(total-positive)/2,
                rank_biserial=(2*positive-total)/total if total else None,
                p=extreme / (1 << before))


def holm(rows):
    adjusted = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r['p'])):
        adjusted = max(adjusted, min(1., (len(rows)-i)*row['p']))
        row['p_holm'] = adjusted
        row['family_size'] = len(rows)


def effect(d, indices, lower=False):
    import numpy as np
    require(len(d) == 20 and all(map(math.isfinite, d)), 'Incomplete paired metric')
    means = np.asarray(d, dtype=float)[indices].mean(axis=1)
    wins = sum(x < 0 if lower else x > 0 for x in d)
    leave = [(sum(d)-x)/19 for x in d]
    return dict(n=20, mean=mean(d), median=median(d), sample_sd=stdev(d),
                delta=d, ties=d.count(0), wins=wins, losses=len(d)-wins-d.count(0),
                first_ten_mean=mean(d[:10]), second_ten_mean=mean(d[10:]),
                descriptive_bootstrap95=np.quantile(means, [.025, .975]).tolist(),
                leave_one_out=leave, leave_one_out_range=[min(leave),max(leave)])


def contrasts(case):
    batch = case['batch']
    if batch == 'P0':
        return [('K1', 'K0'), ('K0', 'BASE'), ('K1', 'BASE')]
    if batch.startswith('P1'):
        return [('K1', 'BASE')] + ([('K1', 'OFF')] if 'OFF' in case['arms'] else [])
    if batch == 'P3':
        return [(f'K{k}', 'K0') for k in range(1, 9)]
    return [('K1', 'K0')] + ([
        ('K1', 'OFF'), ('half', 'K1'), ('low', 'K1'), ('high', 'K1'),
        ('over', 'K1'), ('MAD', 'K1')] if 'OFF' in case['arms'] else [])


def summarize(records):
    import numpy as np
    by_cell, tests = defaultdict(list), []
    for rec in records:
        by_cell[rec['case']['cell']].append(rec)
    # Use the same resamples within a cohort, retaining inter-arm dependence.
    indices = np.random.default_rng(173).integers(20, size=(10000, 20))
    result = dict(unit='distinct image within cell, previously evaluated panel',
                  primary_metric='psnr', direction='candidate minus reference',
                  test='two-sided exact Wilcoxon, zero removed, doubled midranks',
                  assumptions='independent symmetric image differences; exploratory on reused images',
                  correction='Holm over all prespecified PSNR contrasts in this batch',
                  interval='paired image percentile bootstrap, 10000 draws, seed 173, descriptive',
                  cells={})
    for cell, rows in by_cell.items():
        case = rows[0]['case']
        require(len(rows) == len({r['case']['image_sha256'] for r in rows}) == 20, cell)
        stats = result['cells'][cell] = dict(
            image_ids=[r['case']['image_id'] for r in rows],
            observations=[r['observation']['y']['sha256'] for r in rows],
            means={}, comparisons={})
        stats['timing_status'] = {k:sum(r['timing_status'] == k for r in rows)
                                  for k in sorted({r['timing_status'] for r in rows})}
        stats['timing_qualified'] = all(r['timing_status'] == 'no_other_pid_sampled' for r in rows)
        for arm in case['arms']:
            stats['means'][arm] = {m: mean(r['arms'][arm][m] for r in rows)
                                  for m in (*METRICS, 'seconds', 'physical_rmse')}
        for a, b in contrasts(case):
            item = stats['comparisons'][a+'-'+b] = {}
            for m in (*METRICS, 'physical_rmse'):
                d = [r['arms'][a][m]-r['arms'][b][m] for r in rows]
                lower = m in ('lpips', 'physical_rmse')
                item[m] = effect(d, indices, lower=lower)
                worst = (max if lower else min)(d)
                item[m].update(worst=worst, worst_image=stats['image_ids'][d.index(worst)])
            item['median_time_ratio'] = median(r['arms'][a]['seconds']/r['arms'][b]['seconds']
                                               for r in rows)
            item['psnr_test'] = signed_rank(item['psnr']['delta'])
            tests.append(item['psnr_test'])
        if 'MAD' in case['arms']:
            ratios = [r['mad']['value']/case['sigma'] for r in rows]
            stats['mad_validation'] = dict(ratios=ratios, median_ratio=median(ratios),
                mean_relative_bias=mean(ratios)-1, mean_absolute_relative_error=mean(abs(v-1) for v in ratios))
    holm(tests)
    for cell in result['cells'].values():
        for item in cell['comparisons'].values():
            item['joint_screen'] = (item['psnr']['mean'] >= .1 and item['psnr']['wins'] >= 15
                                    and item['psnr_test']['p_holm'] <= .05 and item['ssim']['mean'] >= 0
                                    and item['lpips']['mean'] <= 0 and item['median_time_ratio'] <= 1.2)
            item['qualified_screen'] = item['joint_screen'] and cell['timing_qualified']
    return result
