"""Frozen within-image contrasts. Lower LPIPS is better."""
from math import isfinite
from utils.a173.plan import require
from .trajectory import ARMS

TOL = 1e-5


def effects(values, issues):
    require(set(values)==set(ARMS) and all(map(isfinite,values.values())),'Missing terminal LPIPS')
    gap = values['11']-values['00']
    reasons = list(issues)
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
