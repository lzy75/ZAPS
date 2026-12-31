"""Preserve both within-case stages. No cross-stage subtraction or best-of selection."""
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
from .evidence import cases, PIN, RESULT

PRODUCTS = ('SUMMARY.txt','paired_per_image.csv','statistics.json')


def tabulate(rows):
    for row in rows:
        c = row['case']
        for probe in [None,*row['probes']]:
            stages = ('direct','after_readout') if probe else ('terminal',)
            for stage in stages:
                block = probe[stage] if probe else row[stage]
                for kind,series in block.items():
                    for name,metrics in series.items():
                        yield dict(task=c['task'],image_id=c['image_id'],t=probe['t'] if probe else '',
                                   s=probe['s'] if probe else '',stage=stage,kind=kind,arm=name,
                                   **{k:v for k,v in metrics.items() if k!='proof'})


def summarize(rows,pin,elapsed,admission=None):
    require([r['case'] for r in rows]==cases(),'Incomplete or reordered six-case panel')
    charges = Counter()
    physical = Counter()
    for row in rows:
        charges.update(row['ledger']['total'])
        physical.update(row['ledger']['offline_cpu'])
    headers = ['A175 mechanism only | '+pin,'A174 '+PIN+' | archive '+RESULT,
        'SR exact row/null. Motion periodic DFT weak |K| <= .05 is approximate, rank unknown.',
        'Measurement: observed = clean + noise + signed cross. Raw model [-1,1] scale before clipping.',
        'PSNR/SSIM clipped uint8/255; LPIPS clipped FP32. Deltas left minus right within stage.',
        'Replay F={replay_F} (rejected included), extra readout F={readout_F}, optimizer B={optimizer_backward_completed}, input VJP={input_vjp_attempts} JVP={input_jvp_attempts}'.format_map(charges),
        'Sampler/readout actions '+str(dict(charges)),
        'Separate CPU actions (includes reference) '+str(dict(physical)),
        f'Wall through analysis {elapsed:.3f} s, excludes upload.']
    if admission:
        headers.append('CPU admission actions '+str(dict(sum(
            (Counter(v) for v in admission['observations'].values()),Counter()))))
        headers.append('Admission %.3f s | model load %.3f s'%(
            admission['qualification_seconds'],admission['load_seconds']))
    gaps,issues = [],[]
    for row in rows:
        log = row['ledger']
        headers.append(row['key']+' '+json.dumps(log['source'],ensure_ascii=False)+
                       ' F='+str(log['total']['forwards'])+' s=%.3f'%row['wall_seconds'])
        if log['B_replay'].get('within_fp32') is False:
            issues.append(row['key']+' replay B differs from original beyond FP32')
        for a,delta in log['archived_metric_delta'].items():
            if any(abs(v)>1e-5 for v in delta.values()):
                issues.append(row['key']+' '+a+' endpoint differs from archive '+str(delta))
        for p in row['probes']:
            ref = p['reference']
            label = f"{row['key']} {p['t']}->{p['s']}"
            if ref['qualified']:
                gaps.append(ref['J_gap'])
                headers.append(label+' Jgap=%.7g rho=%.2g n=%d angle=%s'%(
                    ref['J_gap'],ref['normal_relative'],ref['iterations'],ref['angle_deg']))
            else:
                issues.append(label+' reference unavailable '+str(ref))
    headers.append('Qualified references %d/24'%len(gaps))
    headers += ['LIMIT '+x for x in issues]
    series = list(tabulate(rows))
    for task in ('super_resolution','motion_deblur'):
        subset = [r for r in series if r['task']==task]
        fields = ['raw_mse','clipped_mse','metric_mse','psnr','ssim','lpips',
                  'clean_measurement_mse','observed_mse','noise_mse','noise_cross']
        fields += (['row_mse','null_mse'] if task=='super_resolution' else
                   ['periodic_strong_mse','periodic_weak_mse'])
        headers.append(task+' | stage t arm n | '+' '.join(fields))
        groups = {}
        for r in subset:
            key = (r['stage'],str(r['t']),r['arm'])
            groups.setdefault(key,[]).append(r)
            if r['stage']=='terminal':
                headers.append(r['image_id']+' '+r['arm']+' | '+' '.join(f'{r[k]:.7g}' for k in fields))
        for group,group_rows in groups.items():
            headers.append(' '.join(group)+' '+str(len(group_rows))+' | '+
                           ' '.join(f'{mean(r[k] for r in group_rows):.7g}' for k in fields))
    stats = dict(pin=pin,parent=PIN,archive=RESULT,admission=admission,status='complete',issues=issues,
                 qualified_references=len(gaps),observed=charges,offline_cpu=physical,
                 seconds_before_export=elapsed,rows=rows)
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output,fieldnames=sorted({k for r in series for k in r}))
    writer.writeheader()
    writer.writerows(series)
    return {'SUMMARY.txt':('\n'.join(headers)+'\n').encode(),
            'paired_per_image.csv':output.getvalue().encode(),
            'statistics.json':(json.dumps(stats,allow_nan=False,sort_keys=True,indent=2)+'\n').encode()}


def publish(root, files):
    prefix = 'synced_results/diag_a175_sr_mechanism/'+root.name
    prior = []
    for name,url,port in reversed(transport.ROUTES):
        try:
            with TemporaryDirectory(prefix='a175-results-') as tmp:
                tip = sync.attempt(transport.Git(tmp,port),url,prefix,files)
            guard.save(root/'sync.json',dict(status='verified',route=name,path=prefix,tip=tip,prior=prior))
            print('A175 sync verified',prefix,tip,flush=True)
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
        print('WARNING A175 sync incomplete.',exc,'Local products:',root/'publish',file=sys.stderr,flush=True)
