"""Eight endpoints per image, with no pooling of directions, images or tasks for the test."""
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from statistics import mean
import sys
from tempfile import TemporaryDirectory

from utils.a173 import sync
from utils.a173.plan import require, digest
from utils.a174 import guard, transport
from . import evidence as ev, rules
from .trajectory import ARMS, SWAPS

PRODUCTS = ('SUMMARY.txt','paired_per_image.csv','statistics.json')
FLAGS = ('current_paired','current_defined','history_eligible','history_defined')


def publish(root, files):
    prefix = 'synced_results/diag_a176_suffix/'+root.name
    prior = []
    for name,url,port in reversed(transport.ROUTES):
        try:
            with TemporaryDirectory(prefix='a176-results-') as tmp:
                tip = sync.attempt(transport.Git(tmp,port),url,prefix,files)
            guard.save(root/'sync.json',dict(status='verified',route=name,path=prefix,tip=tip,prior=prior))
            print('A176 sync verified',prefix,tip,flush=True)
            return
        except (sync.TransportError,OSError) as exc:
            prior.append(dict(route=name,error=str(exc)))
            guard.save(root/'sync.json',dict(status='pending',prior=prior))
    raise sync.TransportError('All three routes failed')


def finish(root, files):
    require(set(files)==set(PRODUCTS),'Unexpected result set')
    stage = root/'assembly'
    stage.mkdir()
    manifest = {k:guard.store(stage/k,b) for k,b in files.items()}
    require(all(digest(stage/k)==manifest[k]==sha256(b).hexdigest() for k,b in files.items()),
            'Output changed during assembly')
    stage.rename(root/'publish')
    guard.save(root/'status.json',dict(status='complete',manifest=manifest))
    print(files['SUMMARY.txt'].decode(),end='',flush=True)
    try:
        publish(root,files)
    except Exception as exc:
        print('WARNING A176 sync incomplete.',exc,'Local products:',root/'publish',file=sys.stderr,flush=True)


def flat(metric):
    return {k:v for k,v in metric.items() if k!='proof'}


def comparison(row):
    q = row['terminal']
    return {a+'-'+b:{k:v-q[b][k] for k,v in flat(q[a]).items()}
            for a,b in [('11','00'),('01','00'),('11','10'),('01_2','00'),
                        ('11','10_2'),('01_1','00'),('11','10_1')]}


def tabulate(row):
    case,log,e = row['case'],row['ledger'],row['effects']
    for arm in ARMS:
        n = SWAPS[arm][1] if arm in SWAPS else 30
        rec = log['phases'][arm]
        base = SWAPS[arm][0] if arm in SWAPS else ''
        result = dict(task=case['task'],image_id=case['image_id'],key=row['key'],arm=arm,
                      background=base,jumps=n,policy=log['steps'][arm][0]['policy'],
                      source=log['source']['path'],case_seconds=row['wall_seconds'],
                      phase_seconds=rec['seconds'],actual_arm_F=rec['counts']['forwards'],
                      G=e['G'],current_undefined=' | '.join(e['undefined']),
                      history_issues=' | '.join(row['history_issues']),
                      source_reasons=' | '.join(log['source']['reasons']),
                      **{k:row[k] for k in FLAGS},
                      **flat(row['terminal'][arm]))
        for window,w in e['windows'].items():
            result['joint_'+window] = w['joint']
            result['interaction_'+window] = w['interaction']
            result['sign_agree_'+window] = w['agree']
            for direction in ('inject','remove'):
                for k,v in w[direction].items():
                    result[f'{direction}_{k}_{window}'] = v
        yield result


def hits(group, flag):
    out = {}
    for n in ('15','2','1'):
        windows = [r['effects']['windows'][n] for r in group if r[flag]]
        out[n] = dict(
            inject=sum(w['inject']['majority'] for w in windows),
            remove=sum(w['remove']['majority'] for w in windows),
            joint=sum(w['joint'] for w in windows))
    return out


def rollup(group):
    # Historical hits are a subset of current hits, using the same within-image contrasts.
    return dict(planned=len(group),**{f:sum(r[f] for r in group) for f in FLAGS},
                current_undefined=[r['key'] for r in group if not r['current_defined']],
                history_ineligible=[r['key'] for r in group if not r['history_eligible']],
                descriptive_means_all={a:{k:mean(r['terminal'][a][k] for r in group)
                                           for k in flat(group[0]['terminal'][a])} for a in ARMS},
                current_hits=hits(group,'current_defined'),history_hits=hits(group,'history_defined'))


def summarize(rows,pin,elapsed,admission=None):
    require([r['case'] for r in rows]==ev.CASES(),'Incomplete or reordered six-case panel')
    charges,physical = Counter(),Counter()
    lines = ['A176 suffix diagnosis | '+pin,'A175 '+ev.PIN+' archive '+ev.RESULT,
             'A174 '+ev.prior.PIN+' archive '+ev.prior.RESULT,
             'Historical A174 SR B-K0 LPIPS +0.0598624 (9/10 worse), motion B-K1 +0.0070099.',
             'Below: this run only. Each arm follows its own trajectory. G = LPIPS(11)-LPIPS(00).',
             '00 K0, 11 B, 01 K0 to B, 10 B to K0. _2 and _1 switch only the last two or one.',
             'Inject = 01-00, remove = 11-10. Paired current runs, including cold, use G > 1e-5.',
             'History counts restrict the same contrasts to verified A174 originals and A174/A175 reproduction.',
             'Each strict >50% hit is per image. NA retains raw deltas. No cross-task test.',
             'Metrics: PSNR/SSIM clipped uint8/255, LPIPS clipped FP32. Other MSEs on raw model scale.',
             'Ry = R0 + noise + cross. SR exact row/null. Motion periodic strong/weak proxy, rank unknown.']
    data = []
    for row in rows:
        log,q = row['ledger'],row['terminal']
        assessment = rules.assess(q,log,row['history_issues'])
        require(all(row[k]==v for k,v in assessment.items()),'Changed endpoint comparison')
        e = assessment['effects']
        row['paired'] = comparison(row)
        charges.update(log['total'])
        physical.update(log['offline_cpu'])
        data.extend(tabulate(row))
        lines += ['',row['key']+' '+json.dumps(log['source'],ensure_ascii=False),
                  ' '.join(f'{f}={row[f]}' for f in FLAGS)+' history_issues='+json.dumps(row['history_issues']),
                  'Historical parent checks '+json.dumps({k:{f:v for f,v in c.items() if f!='delta'}
                      for k,c in row['checks'].items()},sort_keys=True),
                  'F='+str(log['total']['forwards'])+' rejected F='+str(log['total']['rejected_F'])+
                  ' seconds=%.3f'%row['wall_seconds'],
                  'G=%+.9g  '%e['G']+('NA '+', '.join(e['undefined']) if e['undefined'] else 'defined')]
        for n,w in e['windows'].items():
            def show(d):
                a = w[d]
                ratio = 'NA' if a['ratio'] is None else '%.8g'%a['ratio']
                return f"{d}={a['delta']:+.9g} ratio={ratio} hit={a['majority']} sign_vs_G={a['same_sign']}"
            lines.append(f"{n} jumps | {show('inject')} | {show('remove')} | joint={w['joint']} agree={w['agree']}")
        lines.append('Clean readout evidence '+json.dumps(row['propagation']))
        fields = ['psnr','ssim','lpips','raw_mse','clean_measurement_mse','observed_mse',
                  'noise_mse','noise_cross']
        fields += ['row_mse','null_mse'] if 'row_mse' in q['00'] else ['periodic_strong_mse','periodic_weak_mse']
        lines.append('arm '+' '.join(fields)+' F seconds')
        for a in ARMS:
            phase = log['phases'][a]
            lines.append(a+' '+' '.join('%.8g'%q[a][k] for k in fields)+
                         ' %d %.3f'%(phase['counts']['forwards'],phase['seconds']))
    cells = {}
    for task in ('super_resolution','motion_deblur'):
        group = [r for r in rows if r['case']['task']==task]
        cell = cells[task] = rollup(group)
        lines += ['',task+' | '+' '.join(f"{f}={cell[f]}/{cell['planned']}" for f in FLAGS),
            'current_hits '+json.dumps(cell['current_hits']),
            'history_hits '+json.dumps(cell['history_hits']),
            'Descriptive means, all three | arm PSNR SSIM LPIPS']
        for arm,v in cell['descriptive_means_all'].items():
            lines.append(arm+' %.7f %.7f %.7f'%(v['psnr'],v['ssim'],v['lpips']))
    time_by_phase = Counter()
    for r in rows:
        for key in ('phases','rejected'):
            for name,record in r['ledger'].get(key,{}).items():
                time_by_phase[key+'.'+name] += record['seconds']
                time_by_phase['backward_included'] += record['backward_seconds']
                time_by_phase['Adam_step_included'] += record['adam_seconds']
    lines += ['','Phase seconds (backward and Adam included) '+json.dumps(time_by_phase),
              'Observed work including rejected attempts '+json.dumps(charges,sort_keys=True),
              'Separate CPU evaluation '+json.dumps(physical,sort_keys=True),
              'Wall before export %.3f s, excludes sync.'%elapsed]
    if admission:
        lines.append('CPU admission '+str(dict(sum((Counter(v) for v in
                     admission['observations'].values()),Counter()))))
        lines.append('Admission %.3f s, load %.3f s'%(admission['qualification_seconds'],admission['load_seconds']))
    stats = dict(status='complete',pin=pin,parent=ev.PIN,archive=ev.RESULT,original=ev.prior.PIN,
                 original_archive=ev.prior.RESULT,phase_seconds=time_by_phase,admission=admission,observed=charges,offline_cpu=physical,
                 seconds_before_export=elapsed,cells=cells,rows=rows)
    table = io.StringIO(newline='')
    writer = csv.DictWriter(table,fieldnames=sorted({k for r in data for k in r}))
    writer.writeheader()
    writer.writerows(data)
    return {'SUMMARY.txt':('\n'.join(lines)+'\n').encode(),'paired_per_image.csv':table.getvalue().encode(),
            'statistics.json':(json.dumps(stats,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()}
