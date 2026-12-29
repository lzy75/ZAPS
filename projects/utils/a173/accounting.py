"""Per-attempt observed work, including partial phases. Never bill a failed arm its plan."""
from collections import Counter
import shutil

from .plan import require

MIB = 1 << 20
PREFIX_BYTES = 71575089  # 256^2 CPU FFHQ inpainting, f616b6de (prefix.pt)


def capacity(root, cases, volume=None):
    # Existing artifacts (including failed attempts) are already charged by disk_usage.
    pending = [c for c in cases if not (root/'cases'/c['key']/'completed.json').is_file()]
    parts = Counter()
    for c in pending:
        if c['host'] == 'zaps':
            parts['prefix'] += max(72*MIB, PREFIX_BYTES)
        n = len(c['arms'])
        parts['observation'] += 4*MIB
        parts['outputs'] += n*MIB
        parts['traces_and_ledger'] += (2+n*(4 if c['host']=='dps' else 1))*MIB
        if c['representative']:
            parts['gallery'] += (n+2)*MIB
    # Export re-assembles all records and representative images, including completed cases.
    parts['assembly'] = MIB*sum(1+(len(c['arms'])+2 if c['representative'] else 0) for c in cases)
    parts['reserve'] = max(512*MIB, sum(parts.values())//4)
    need = sum(parts.values())
    free = shutil.disk_usage(volume or root).free
    return dict(pending=len(pending), required=need, free=free, bytes=dict(parts))


def queue_space(root):
    from .plan import BATCHES, matrix
    from .records import save
    from .link import sibling
    parts = {}
    for batch in BATCHES:
        directory = sibling(root,batch)
        if (directory/'publish').is_dir():
            continue
        parts[batch] = capacity(directory, list(matrix(batch)), root.parent)['required']
    free = shutil.disk_usage(root.parent).free
    save(root.parent/'capacity.json',dict(batches=parts, free=free))
    require(free >= sum(parts.values()), 'Insufficient storage for remaining queue: '+str(parts))


def admit(root, cases):
    from .records import save
    report = capacity(root, cases)
    save(root/'capacity.json', report)
    require(report['free'] >= report['required'], 'Insufficient storage: '+str(report))
    return report


def add_counts(totals, counts):
    for k, v in counts.items():
        if isinstance(v,int) and not isinstance(v,bool):
            totals[k] += v
        elif k == 'operator_actions':
            for key, n in v.items():
                totals['operator.'+key] += n


def billed(rows):
    total = Counter()
    arms = 0
    for r in rows:
        if r['prefix']:
            add_counts(total, r['prefix']['counts'])
        for a in r['arms'].values():
            add_counts(total, a['counts'])
            arms += 1
    return dict(arms=arms, actual_F=total['forwards'], optimizer_B=total['optimizer_backward_completed'],
                input_VJP=total['input_vjp_completed'], input_JVP=total['input_jvp_attempts'],
                equivalent_F=total['forwards']+sum((len(r['arms'])-1)*r['prefix']['counts']['forwards']
                                                  for r in rows if r['prefix']))


def snapshot(folder):
    from .records import read
    record = folder/'run.json'
    data = {}
    if record.is_file():
        try:
            data = read(record)
        except (ValueError, OSError):
            pass
    phases = data.get('counts',{})
    if not phases:
        phases = {k:v['counts'] for k,v in data.get('arms',{}).items() if 'counts' in v}
    counters = Counter()
    for c in phases.values():
        add_counts(counters,c)
    # A user pre-hook can fail even before the historical counter's own pre-hook.
    monitor = folder/'observed.json'
    if monitor.is_file():
        calls = read(monitor)
        for k in ('forward_attempts','forwards'):
            counters[k] = max(counters[k],calls[k])
    seconds = data.get('prefix_seconds',0.)+sum(
        a.get('suffix_seconds',a.get('seconds',0.)) for a in data.get('arms',{}).values())
    evaluation = sum(a.get('metric_seconds',a.get('evaluation_seconds',0.))
                     for a in data.get('arms',{}).values())
    return dict(phase=data.get('phase'), counts=dict(counters),
                closed_sampling_seconds=seconds, closed_evaluation_seconds=evaluation)


def aggregate(root, rows):
    from .records import read
    successes = {(r['case']['key'],r['attempt']) for r in rows}
    failed, closed = Counter(), Counter()
    retries, missing = [], 0
    for folder in sorted((root/'cases').glob('*/attempt-*')):
        if (folder.parent.name, folder.name) in successes:
            continue
        failure = folder/'failure.json'
        if failure.exists():
            record = read(failure)
            costs = record['cost']
        else:
            missing += 1
            costs = snapshot(folder)
        add_counts(failed,costs['counts'])
        retries.append(dict(key=folder.parent.name,attempt=folder.name,cost=costs,
                            status='failed' if failure.exists() else 'interrupted'))
    for r in rows:
        if r['prefix']:
            add_counts(closed,r['prefix']['counts'])
        for a in r['arms'].values():
            add_counts(closed,a['counts'])
    # Compare by phase wall time, never sum duplicated method-equivalent prefixes.
    return dict(success_counts=dict(closed), retry_counts_lower_bound=dict(failed),
        retries=retries, interrupted=missing, retry_wall_seconds_lower_bound=sum(
            x['cost'].get('elapsed_seconds',x['cost']['closed_sampling_seconds']+
                          x['cost']['closed_evaluation_seconds']) for x in retries),
        success_sampling_seconds=sum((r['prefix'] or {}).get('seconds',0.)+
            sum(a.get('suffix_seconds',a['seconds']) for a in r['arms'].values()) for r in rows),
        success_evaluation_seconds=sum(a.get('evaluation_seconds',0.) for r in rows for a in r['arms'].values()),
        success_wall_seconds=sum(r['case_wall_seconds'] for r in rows),
        model_load_seconds=sum(r.get('model_load_seconds',0.) for r in rows))
