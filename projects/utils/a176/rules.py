"""Frozen within-image contrasts. Lower LPIPS is better."""
from math import isfinite
from utils.a173.plan import require
from .trajectory import ARMS, CUTS, FULL, SWAPS, paired

TOL = 1e-5


def assess(terminal, ledger, history_issues):
    """Recheck the current paired record at evaluation and export, independent of cache provenance."""
    steps,forks = ledger['steps'],ledger['forks']
    require(set(steps)==set(ledger['endpoints'])==set(ARMS) and set(forks)==set(SWAPS)
            and ledger['measurement'] and ledger['y'] and ledger['standard_noise']
            and ledger['gram']['status']=='passed' and all(len(steps[a])==30 for a in FULL),
            'Incomplete current pairing')
    paired(steps['00'],steps['11'])
    for arm,(parent,n) in SWAPS.items():
        cut = forks[arm]
        require(len(steps[arm])==n and cut['parent']==parent and cut['paired_jumps']==n
                and cut['same_entry'] and cut['t']==steps[arm][0]['t']==CUTS[n]
                and cut['parent_x']==steps[parent][-n]['x'], 'Invalid current fork '+arm)
        paired(steps[parent],steps[arm])
    result = effects({a:q['lpips'] for a,q in terminal.items()})
    defined = not result['undefined']
    return dict(current_paired=True,current_defined=defined,effects=result,
                history_eligible=not history_issues,history_defined=defined and not history_issues,
                history_issues=history_issues)


def effects(values):
    """Only this run's paired endpoints enter the contrast and its denominator."""
    require(set(values)==set(ARMS) and all(map(isfinite,values.values())),'Missing terminal LPIPS')
    gap = values['11']-values['00']
    reasons = []
    if gap <= TOL:
        reasons.append('nonpositive G' if gap<=0 else 'G within 1e-5')
    out = {}
    for n,tail in ((15,''),(2,'_2'),(1,'_1')):
        inject = values['01'+tail]-values['00']
        remove = values['11']-values['10'+tail]
        def compare(c):
            return dict(delta=c,sign=(c>0)-(c<0),same_sign=(gap*c>0),
                        ratio=None if reasons else c/gap,
                        majority=None if reasons else 2*c>gap)
        a,b = compare(inject),compare(remove)
        out[str(n)] = dict(inject=a,remove=b,interaction=remove-inject,
                           agree=inject*remove>0,joint=None if reasons else a['majority'] and b['majority'])
    return dict(G=gap,undefined=reasons,windows=out)


def separation(clean, contrasts):
    """Readouts at 95 and 48 precede both short interventions. Never infer from a ratio alone."""
    early = {}
    for t in (95,48):
        ell = {a:clean[a][t]['lpips'] for a in ('00','11','01','10')}
        early[str(t)] = dict(inject=ell['01']-ell['00'],remove=ell['11']-ell['10'])
    w = contrasts['windows']
    # Both shortened windows must miss half by a numerical margin AND
    # fall short of the long intervention in each background.
    short = all(abs(w[n][side]['delta'])+TOL < min(.5*contrasts['G'],w['15'][side]['delta'])
                for n in ('1','2') for side in ('inject','remove'))
    prior = any(min(point.values())>TOL for point in early.values())
    return dict(early=early,short_insufficient=None if contrasts['undefined'] else short,
                earlier_separation=prior,
                consistent_with_accumulation=None if contrasts['undefined'] else
                w['15']['joint'] and short and prior)
