"""Rebuild the compact A175 evidence file from a local copy of the signed return.
Run with PYTHONPATH=projects:. and the directory containing the three archived files.
"""
import csv
import json
from pathlib import Path
import sys

from utils.a173.plan import digest
from utils.a175 import evidence as old
from utils.a176 import evidence as ev

FILES = dict(zip(('SUMMARY.txt','paired_per_image.csv','statistics.json'), (
    'c1cccf965d30d343c0cb7b3cc14f2234defb976e918dd2252ff3c0eaf2bc90ce',
    'd93343ffe0e28b4f3f615b99efda37954b0e0652217984c81cdec125c822acfa',
    'eb9d0d4954e9db0223c85e462ac7314a847d6acb18007991fd30fae7cc0b2d60')))


def extract(directory):
    assert all(digest(directory/name)==sha for name,sha in FILES.items())
    data = json.loads((directory/'statistics.json').read_bytes())
    assert data['pin']==ev.PIN and data['parent']==old.PIN and data['archive']==old.RESULT
    assert data['status']=='complete' and not data['issues'] and data['qualified_references']==24
    assert [r['case'] for r in data['rows']]==ev.CASES()
    with (directory/'paired_per_image.csv').open() as csvfile:
        assert len(list(csv.DictReader(csvfile)))==324
    cases = {}
    for r in data['rows']:
        l = r['ledger']
        assert l['B_replay']['bitwise'] and l['source']['path']=='prefix'
        cases[r['key']] = dict(
            source={k:l['source'][k] for k in ('manifest','attempt','prefix_sha256')},
            expected=l['expected'],prefix=l['prefix'],
            endpoints={k:l['endpoints'][k] for k in ('K0','B')},
            terminal={k:{m:v for m,v in r['terminal']['absolute'][k].items() if m!='proof'}
                      for k in ('K0','B')},
            innovations={str(p['t']):p['state']['innovation']['sha256'] for p in r['probes']})
    return dict(pin=data['pin'],result=ev.RESULT,run=ev.RUN,parent=data['parent'],
                archive=data['archive'],files=FILES,cases=cases)


if __name__=='__main__':
    print(json.dumps(extract(Path(sys.argv[1])),allow_nan=False,sort_keys=True,indent=2))
