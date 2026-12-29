"""R-pinned observation fingerprints. Rebuild offline from frozen local Git objects."""
import csv
import io
import json
import subprocess

from .plan import HERE, RESULTS, digest, frozen, require

PATH = HERE/'observations_v1.json'
SHA = 'e23b661631b63ba388bbc1b89d958d6095380b97e1054860e59f2370133505c8'
SOURCES = {
    'D': 'diag_a160_zaps_dps/paired_per_image.csv',
    'P': 'synced_results/diag_a160_v2/paired_per_image.csv',
    'J': 'synced_results/diag_a161_paper_table_completion/20261204T130644Z-XEL2t8X5/p0/paired.csv',
    'M': 'synced_results/diag_a170_mechanism_ablation/20261214T065047Z-VH1DJ5ti/paired_per_image.csv',
    'G': 'synced_results/diag_a171_imagenet_depth_complete/20261214T150222Z-yos4Jlp6/paired_per_image.csv',
    'H': 'synced_results/diag_a172_holdout_pigdm/20261215T055640Z-I1Nfy1vV/paired_per_image.csv',
}


def rebuild():
    images = frozen()
    table = {}
    for source, path in SOURCES.items():
        raw = subprocess.check_output(['git','show',RESULTS+':'+path])
        for n, r in enumerate(csv.DictReader(io.StringIO(raw.decode())), 2):
            if source == 'M' and r['dataset'] != 'imagenet':
                continue
            ds = r.get('dataset', 'imagenet' if source == 'J' else 'ffhq')
            host, i = r.get('host', 'zaps'), r['image_id']
            if 'image_sha256' in r:
                require(images[ds][i] == r['image_sha256'], 'Historical image mismatch')
            key = '_'.join([ds, host, r['task'], 'n050', i])
            encoding = 'raw' if source in 'JMG' else 'typed'
            item = [encoding,r['observation_sha256']]
            entry = table.setdefault(key,item+[{}])
            require(entry[:2] == item, 'Conflicting history '+key)
            entry[2].setdefault(source,n)
    require(len(table) == 200, 'Incomplete history')
    lines = ['  '+json.dumps(k)+': '+json.dumps(table[k], sort_keys=True) for k in sorted(table)]
    return '{\n'+',\n'.join(lines)+'\n}\n'


def historical(cases):
    require(digest(PATH) == SHA, 'Historical observation table changed')
    table = json.loads(PATH.read_text())
    return {c['key']:table.get(c['key']) for c in cases}


def compare(c, payload, expected):
    if not expected:
        why = 'A157 used different measurement seed' if c['batch']=='P2' else 'no frozen y for this image/task'
        return dict(status='new', reason=why)
    encoding, expected_sha, lines = expected
    if encoding == 'raw':
        from utils.a161_imagenet import tensor_id
    else:
        from utils.a156_frozen_scalar_runtime import tensor_id
    actual = tensor_id(payload['y'])['sha256']
    require(actual == expected_sha, 'Historical y mismatch: '+c['key'])
    return dict(status='matched', encoding=encoding, sha256=actual, lines=lines)


if __name__ == '__main__':
    print(rebuild(), end='')
