"""Frozen ImageNet identities and numeric gates for A159."""
import math
from pathlib import Path

from utils.a156_frozen_scalar_evidence import ref
from utils import a156_frozen_scalar_runtime as rt
from utils import paper_clock_alignment as protocol
from utils.diag_imagenet_closed_blur import DATA, MANIFEST

files = rt.files
A156 = '0c762c4671a5bc1bad5e29cc1056ba33cd1748ae'
A157 = '52939152913f0e5f21abc8f5e460958a0c2497b6'
A114 = '3ddd77f04d01622b58ef409702f9abd7ba50bfcf'
A114_PLAN = 'projects/server_records/refinement_confirmation_5a0aade4edc6e5b7/A114/plan.json'
A114_PLAN_SHA = '871592851e207cf571ff81c2abdf3216525c982756e4c8fa48b4442e64400b08'
MANIFEST_SHA = '720c0f5ce7c0f2496f6376b71946369e945f3e5f5f9c9dd82c184c332a676d3c'
MOTION_SHA = '1296d9174030d2e40ba8145cda0043f1bc1dd53ce9b4812339fd1eb73e064825'
MOTION = Path(rt.runtime.rules.ROOT) / 'motion_kernel.npy'
CHECKPOINT = Path(protocol.CHECKPOINTS['imagenet']['path'])
SIGMA = .05
IMAGE_HASHES = {
    '00000': '071e0ff9f5f3b19fa6b5c9d1aba03374dea5f8541b174410c6b49ce78fa5858e',
    '00001': '1d65095a3afcd0f54d93156ba264afaf4c668ad4134045db3f7d45cee1bb7ccb',
    '00002': '6f53f68fd82d8f28965a70aa5a2be5c852b79db7f2e8ba05b4d24ca1eaa9ae80',
    '00003': '0bf703fee114c10aa78d791ea2fe47383ff2545616aa0919e9d4503390a7dac7',
    '00004': '07bef7b7c9af48fbb5cdfd23766b62e05f1537aeecefee49597be50faddb861c',
    '00005': '64dfd92b40893937b8165e222f41e1737a4b6e65838c4504051d384eda3b2538',
    '00006': '29ca68dcf9328111f01cf89bcc3474726c327b46408e87196ac140044c80f831',
    '00007': '8e6596ea919c2b8fdc3bc3f432da3e391f433c8d072aee5a2b371df313d3d046',
    '00008': '72612ffea7347fb104101be677535f045a649af2893a8dbea4d80dabed52f194',
    '00009': 'ff52546b96dde9c5f35771516079546b58bdd58e43ece6d3085cb3ec3ae0f33a',
}
PANEL_SOURCE = dict(experiment='A114', archive_commit=A114, path=A114_PLAN, sha256=A114_PLAN_SHA,
                    rule='all ten image IDs in the archived plan, in its image order')


def checked_ref(path, expected):
    record = ref(path)
    files.require(record['sha256'] == expected, f'Frozen A159 SHA-256 differs: {path}')
    return record


def frozen_images(directory):
    from PIL import Image

    images = {}
    for image_id, sha in IMAGE_HASHES.items():
        path = directory / f'{image_id}.png'
        images[image_id] = checked_ref(path, sha)
        with Image.open(path) as image:
            files.require(image.format == 'PNG' and image.size == (256, 256),
                          f'Unexpected A159 PNG format or dimensions: {path}')
            image.verify()
    return images


def cases(images, task):
    return [dict(dataset='imagenet', task=task, image_id=image_id, image=image['path'],
                 image_sha256=image['sha256'], sigma=SIGMA, seed=1000 + int(image_id),
                 measurement_seed=1000 + int(image_id), kernel_seed=3000 + int(image_id),
                 key=f'imagenet_{task}_{image_id}_n050_s{1000 + int(image_id)}')
            for image_id, image in images.items()]


def observation(clean, seed):
    """Apply the A157 fresh-noise construction in the A156 model domain."""
    import torch

    generator = torch.Generator(device='cpu').manual_seed(seed)
    normal = torch.randn(clean.shape, dtype=clean.dtype, device='cpu', generator=generator)
    y = clean + SIGMA * normal
    realized = y.double() - clean.double()
    rms = float(realized.square().mean().sqrt())
    expected = SIGMA * float(normal.double().square().mean().sqrt())
    max_error = float((realized - SIGMA * normal.double()).abs().max())
    files.require(max_error <= 5e-7 and abs(rms - expected) <= 5e-7 and abs(rms / SIGMA - 1.) <= .02,
                  f'A159 realized noise differs from σ={SIGMA}: rms={rms}, max_error={max_error}')
    return y, normal, dict(observation_tensor=rt.tensor_id(y), standard_noise_tensor=rt.tensor_id(normal),
                           clean_tensor=rt.tensor_id(clean), measured_noise_rms=rms,
                           expected_noise_rms=expected, noise_roundoff_max_abs=max_error)


def audit_steps(arm, detail, state):
    """Recompute each target and verify the physical K1 starts on that scalar ray."""
    import torch

    mode, control = arm.split('_')
    trace = detail['trace']
    audit = state.setdefault('suffix_audits', {})[arm] = dict(status='checking', steps_checked=0)
    initial_gaps = []
    try:
        total_measurements = math.prod(state['observation_tensor']['shape'])
        for row in trace:
            r2, d2, dot = (row[name] for name in
                           ('residual_energy', 'response_energy', 'residual_response_dot'))
            ready = min(r2, d2) > 1e-24
            omega = max(0., 1 - total_measurements * SIGMA * SIGMA / r2) if ready else 0.
            if mode == 'one':
                omega = 1.
            gamma = omega * max(0., dot) / d2 if ready else 0.
            target_energy = omega * omega * r2
            scalar_proxy = max(0., .5 * (target_energy - 2 * gamma * omega * dot + gamma * gamma * d2))
            scalar = row['scalar']
            label = f'{arm} t={row["t"]}'
            files.require(row['target_mode'] == mode and row['sigma'] == SIGMA and
                          row['measurements'] == total_measurements and scalar['resolved'] == ready and
                          scalar['weight'] == row['omega'] == omega and scalar['gamma'] == row['gamma'] == gamma and
                          row['target_energy'] == target_energy and row['scalar_proxy'] == scalar_proxy,
                          f'{label}: step target or scalar multiplier mismatch')
            count = row['counts']
            if control == 'K1':
                before, after, eta = row['proxy_initial'], row['proxy_final'], row['eta']
                gap = abs(before - scalar_proxy)
                eps = 128 * torch.finfo(torch.float32).eps
                accepted = row['status'] == 'CLOSED_DIAGONAL_ACCEPTED'
                audit.update(last_k1=dict(step=row['step'], scalar_proxy=scalar_proxy, proxy_initial=before,
                                          proxy_final=after, initial_gap=gap, eta=eta, counts=count))
                files.require(gap <= eps * max(1., before, scalar_proxy) and
                              0. <= after <= before + eps * max(1., before) and before >= 0. and
                              row['updates'] == count['k1_accepted'] == int(accepted) and
                              count['Ht'] == 2 and count['dwt_analysis'] == 3 and
                              (eta > 0. if accepted else
                               row['status'] in ('ZERO_PROXY_GRADIENT', 'ZERO_PROXY_CURVATURE')
                               and eta == 0. and before == after),
                              f'{label}: nested K1 initializer, descent, or physical update mismatch: '
                              f'{row["status"]} {audit["last_k1"]}')
                initial_gaps.append(gap)
            else:
                files.require(row['status'] == 'CLOSED_SCALAR' and row['updates'] == count['k1_accepted'] == 0
                              and count['Ht'] == count['dwt_analysis'] == 1,
                              f'{label}: scalar arm used a physical update')
            audit['steps_checked'] += 1

        fields = ('measurements', 'response_energy', 'residual_energy', 'residual_response_dot')
        gram = {key: trace[0][key] for key in fields}
        paired = state.setdefault('first_step_gram', gram)
        files.require(paired == gram, f'{arm}: first step differs at the shared suffix state')
        files.require(math.isfinite(detail['loss']), f'{arm}: nonfinite physical residual MSE')
        audit.update(status='passed', max_scalar_proxy_gap=max(initial_gaps, default=None),
                     physical_residual_mse=detail['loss'])
    except Exception as error:
        audit.update(status='failed', error=str(error))
        raise
