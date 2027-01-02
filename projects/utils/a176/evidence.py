"""A175 has endpoint identities and four probe hashes, no persistent latent tensors."""
from pathlib import Path

from utils.a173.plan import PROJECTS, digest, require
from utils.a173.records import read
from utils.a175 import evidence as prior

PIN = '88bf99e62f03b694f07c0e49953d23b6e56f27cb'
RESULT = 'f5b210d93fa5970f132152c9fad7f4cd238ca70f'
RUN = '20261231T123629Z-t0D0WHMA-probes'
CARD = PROJECTS/'experiment_cards/A176_suffix_v1.md'
ARCHIVE = Path(__file__).with_name('anchors_v1.json')
CASES = prior.cases
FIXED = '907d348f6eaf1a5e8d08ae22aebc9eeb81c5cd474b42a96fd3696571d1cacd50'


def archive():
    original = prior.archive()
    require(digest(ARCHIVE) == FIXED, 'A175 evidence changed')
    a = read(ARCHIVE)
    require((a['pin'],a['result'],a['run'],a['parent'],a['archive']) ==
            (PIN,RESULT,RUN,prior.PIN,prior.RESULT) and
            set(a['cases']) == {c['key'] for c in CASES()}, 'Wrong A175 archive')
    for key,anchor in a['cases'].items():
        old = original['cases'][key]
        require(anchor['source']['prefix_sha256']==old['prefix_sha256'] and
                all(anchor['terminal'][k][m]==old['metrics'][k][m]
                    for k in ('K0','B') for m in ('psnr','ssim','lpips')),
                'Inconsistent historical endpoints')
    return original,a['cases']
