"""R-pinned observation fingerprints. Rebuild offline from frozen local Git objects."""
import csv
from copy import deepcopy
import io
import json
import subprocess

from .plan import BLUR_PROTOCOL, HERE, RESULTS, digest, frozen, measurement_protocol, require

PATH = HERE/'observations_v1.json'
SHA = 'e23b661631b63ba388bbc1b89d958d6095380b97e1054860e59f2370133505c8'
POLICY_PATH = HERE/'blur_policy_v1.json'
POLICY_SHA = 'ec0237b4f62e7746b0605cc5767f18f1a87797aaeddc0b558acdb8b807e23844'
require(digest(POLICY_PATH) == POLICY_SHA, 'ImageNet blur measurement policy changed')
POLICY = json.loads(POLICY_PATH.read_text())
require(POLICY['protocol'] == BLUR_PROTOCOL and POLICY['archive_sha256'] == SHA,
        'Measurement policy and sources disagree')
require(digest(PATH) == SHA, 'Historical observation table changed')
ARCHIVED = json.loads(PATH.read_text())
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


def check_protocol(c):
    key, i = c['key'], int(c['image_id'])
    name = measurement_protocol(c['dataset'],c['task'])
    require(c['measurement_protocol'] == name and 'frozen_y_archive' not in c,
            'Unregistered measurement protocol or archived input: '+key)
    if name == BLUR_PROTOCOL:
        require(c['batch'] in ('P0','P3') and c['host'] == 'zaps' and 0 <= i < 20
                and key == f"imagenet_zaps_{c['task']}_n050_{i:05}"
                and c['measurement_seed'] == POLICY['seed_offsets'][c['task']]+i
                and c['seed'] == 1731000+i and c['sigma'] == POLICY['sigma'],
                'ImageNet blur measurement parameters changed: '+key)


def historical(cases):
    require(digest(PATH) == SHA, 'Historical observation table changed')
    require(digest(POLICY_PATH) == POLICY_SHA, 'Measurement policy changed')
    table = ARCHIVED
    # A171 also supplied ImageNet inpainting. Exclude only the 20 enumerated blur keys.
    audit = POLICY['audit_only']
    require({k:v[2] for k,v in table.items() if k.startswith(('imagenet_zaps_gaussian_',
            'imagenet_zaps_motion_'))} == audit, 'Unexpected A114 scope')
    return {c['key']:deepcopy(table.get(c['key'])) for c in cases}


def compare(c, payload, expected, *, device=None):
    check_protocol(c)
    if c['measurement_protocol'] == BLUR_PROTOCOL:
        lines = POLICY['audit_only'].get(c['key'])
        require((not lines and expected is None) or
                (lines and expected == ARCHIVED[c['key']] and expected[2] == lines),
                'Unexpected blur history source: '+c['key'])
        if lines:
            return dict(status='audit_only', encoding='raw', sha256=expected[1], lines=lines,
                        historical_device=POLICY['historical_device'], reason=POLICY['reason'])
    if not expected:
        require(c['key'] not in ARCHIVED, 'Missing mandatory historical y: '+c['key'])
        why = 'A157 used different measurement seed' if c['batch']=='P2' else 'no frozen y for this image/task'
        return dict(status='new', reason=why)
    encoding, expected_sha, lines = expected
    if encoding == 'raw':
        from utils.a161_imagenet import tensor_id
    else:
        from utils.a156_frozen_scalar_runtime import tensor_id
    actual = tensor_id(payload['y'])['sha256']
    require(actual == expected_sha, f"Historical y mismatch: {c['key']} {lines} {encoding} "
            f"device={device} expected={expected_sha} actual={actual}")
    return dict(status='matched', encoding=encoding, sha256=actual, lines=lines)


if __name__ == '__main__':
    print(rebuild(), end='')
