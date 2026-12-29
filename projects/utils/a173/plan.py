"""Frozen A173 study, v1. All cells are paired independently by image bytes."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parents[1]
REPO = PROJECTS.parent
CARD = PROJECTS / 'experiment_cards/A173_thesis20_v1.md'
BASE = '7f81ae0b067d53b61945e23cc321d157afd0d686'
RESULTS = 'e222ebe7eb5c97efbc0611da59ce49bd85245b52'
IMAGES = HERE / 'images_v1.json'
IMAGE_SHA = 'd8ca1375b740d14e4e1ca2e274ece18e87a80969f3d773cccd0bbe83f95bf770'
KERNEL_SHA = '1296d9174030d2e40ba8145cda0043f1bc1dd53ce9b4812339fd1eb73e064825'
TASKS = ('gaussian_deblur', 'motion_deblur', 'inpainting', 'super_resolution')
# Minutes are estimates from run clocks. See card for proxy assumptions.
BATCHES = {'P0': 154.35, 'P1P': 83.21, 'P1D': 418.45, 'P2': 77.85, 'P3': 209.50}
RATIOS = {'half': .5, 'low': .8, 'K1': 1., 'high': 1.2, 'over': 1.5}
BUDGETS = {'zaps': (300, 0, 10), 'pigdm': (100, 100, 0), 'dps': (1000, 1000, 0)}
METRICS = ('psnr', 'ssim', 'lpips')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with Path(path).open('rb') as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def identity(data):
    return sha256(json.dumps(data, allow_nan=False, sort_keys=True,
                             separators=(',', ':')).encode()).hexdigest()


def frozen():
    require(digest(IMAGES) == IMAGE_SHA, 'Image manifest changed')
    db = json.loads(IMAGES.read_text())
    for dataset, start in [('ffhq', 20), ('imagenet', 0)]:
        require(list(db[dataset]) == [f'{i:05}' for i in range(start, start + 20)],
                'Image order changed')
    require(len({v for cohort in db.values() for v in cohort.values()}) == 40, 'Duplicate inputs')
    return db


BLUR_PROTOCOL = 'A173-ImageNet-blur-CPU-v1'


def measurement_protocol(dataset, task):
    if dataset == 'imagenet':
        return BLUR_PROTOCOL if task in TASKS[:2] else 'A161-ImageNet-CPU'
    return 'A160-FFHQ-device'


def matrix(batch):
    require(batch in BATCHES, 'Unregistered batch')
    host = {'P1P': 'pigdm', 'P1D': 'dps'}.get(batch, 'zaps')
    for dataset, images in frozen().items():
        if batch != 'P0' and (dataset == 'imagenet') != (batch == 'P3'):
            continue
        for index, task in enumerate(TASKS[:2] if batch == 'P2' else TASKS):
            for sigma in ((.025, .1) if batch == 'P2' else (.05,)):
                if batch == 'P0':
                    arms = ['BASE', 'K0', 'K1']
                elif batch == 'P3':
                    arms = [f'K{k}' for k in range(9)]
                elif batch == 'P2':
                    arms = ['K0', 'K1']
                    if sigma == .1:
                        arms.extend(['OFF', 'half', 'low', 'high', 'over', 'MAD'])
                else:
                    arms = ['BASE', 'K1'] + (['OFF'] if index < 2 else [])
                cell = f'{dataset}_{host}_{task}_n{round(1000*sigma):03}'
                for j, (image_id, sha) in enumerate(images.items()):
                    n = int(image_id)
                    offset = (401000, 601000, 201000, 1000)[index] if dataset == 'imagenet' else (
                        2000 if host == 'pigdm' else 1000)
                    shift = (j + index) % len(arms)
                    yield dict(batch=batch, dataset=dataset, host=host, task=task,
                               image_id=image_id, image_sha256=sha, seed=1731000+n,
                               measurement_protocol=measurement_protocol(dataset,task),
                               measurement_seed=offset+n, mask_seed=2001000+n, kernel_seed=3000+n,
                               sigma=sigma, key=cell+'_'+image_id, cell=cell,
                               arms=arms[shift:] + arms[:shift], representative=j == 0)


def budget(case):
    n = len(case['arms'])
    f, v, b = BUDGETS[case['host']]
    return dict(arms=n, equivalent_F=n*f, actual_F=270+30*n if b else n*f,
                optimizer_B=9+n if b else 0, input_VJP=n*v, input_JVP=0)


def totals(cases):
    costs = [budget(c) for c in cases]
    return {k: sum(v[k] for v in costs) for k in costs[0]}


def mad(y):
    """Per-channel unit-norm Haar HH1. Median of channel MADs, no ground truth."""
    import numpy as np
    a = np.asarray(y, dtype=np.float64)
    require(a.shape == (1, 3, 256, 256) and np.isfinite(a).all(), 'MAD needs dense RGB')
    b = (a[0, :, ::2, ::2] - a[0, :, ::2, 1::2] -
         a[0, :, 1::2, ::2] + a[0, :, 1::2, 1::2]) / 2
    bands = b.reshape(3, -1)
    estimates = np.median(abs(bands - np.median(bands, axis=1, keepdims=True)), axis=1) / .6744897501960817
    value = float(median(estimates))
    require(math.isfinite(value) and value > 0, 'Invalid MAD')
    return dict(value=value, channels=estimates.tolist())


def sigma_used(arm, sigma, estimate=None):
    if arm in ('OFF', 'BASE'):
        return None
    if arm == 'MAD':
        return estimate['value']
    return sigma * RATIOS.get(arm, 1.)
