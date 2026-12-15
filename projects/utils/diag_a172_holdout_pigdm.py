"""A172 independent ZAPS holdouts and the observation-locked PiGDM comparison."""
import argparse
import csv
import gc
import math
import os
from pathlib import Path
import shutil
from statistics import mean, median
import sys
from time import perf_counter

PROJECTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECTS))

from utils import a160_ffhq_protocol as a160
from utils import a160_native_runtime as rt
from utils import a161_anchor_runtime as anchor
from utils import a161_imagenet as p0
from utils import a171_depth
from utils import diag_a161_paper_table_completion as delivery
from utils import paper_clock_alignment as protocol

require, write = protocol.require, protocol.write
TASKS = ('inpainting', 'super_resolution')
IDS = {'ffhq_zaps': range(30, 40), 'imagenet_zaps': range(10, 20),
       'ffhq_pigdm': range(20, 30)}
ARMS = {'zaps': ('BASE', 'K0', 'K1'), 'pigdm': ('BASE', 'K1', 'damped_05')}
METRICS = ('psnr', 'ssim', 'lpips')
A160_PIN = '5955862c1ee4fc1f29c26bf44a0c98bdbcab90c6'
A171_PIN = 'bb4666c88174ef41cc421309a419555cba3cfeb5'
REFERENCE = PROJECTS / 'reports/a172/a160_pigdm_reference.json'
SERVER_RESULTS = Path('/data0/lzy/ZAPS-results')


def image_file(directory, image_id, dataset):
    filename = f'{image_id}.png'
    candidates = [directory / filename]
    if dataset == 'ffhq':
        server = Path('/home/lzy/FFHQ')
        candidates += [server / '00000/00000' / filename, server / '00000' / filename,
                       server / filename]
    path = next((path for path in candidates if path.is_file()), candidates[0])
    return p0.file_id(path)


def prepare_cases(args, reference):
    from PIL import Image

    historical = {'ffhq': set(reference['images'].values()),
                  'imagenet': set(protocol.read(p0.EVIDENCE)['images'].values())}
    cases = []
    for group, ids in IDS.items():
        dataset, host = group.split('_')
        directory = args.ffhq_dir if dataset == 'ffhq' else args.imagenet_dir
        seen = set()
        for number in ids:
            image_id = f'{number:05d}'
            image = image_file(directory, image_id, dataset)
            sha = image['sha256']
            require(sha not in seen, f'Duplicate image in {group}: {image["path"]}')
            seen.add(sha)
            if host == 'pigdm':
                require(sha == reference['images'][image_id], f'A160 image differs: {image["path"]}')
            else:
                require(sha not in historical[dataset], f'Holdout overlaps archive: {image["path"]}')
            with Image.open(image['path']) as png:
                require(png.format == 'PNG' and png.size == (256, 256), f'Invalid PNG: {image["path"]}')
                png.verify()
            for task in TASKS:
                noise_base = (2000 if host == 'pigdm' else
                              p0.SEED_OFFSETS[task] if dataset == 'imagenet' else 1000)
                cases.append(dict(study='A172b' if host == 'pigdm' else 'A172a',
                                  dataset=dataset, host=host, task=task, image_id=image_id,
                                  image=image['path'], image_sha256=sha, sigma=.05,
                                  seed=1000 + number, measurement_seed=noise_base + number,
                                  mask_seed=2001000 + number, kernel_seed=3000 + number,
                                  key=f'{group}_{task}_{image_id}', representative=number == ids.start))
    return cases


def arm_order(case):
    arms = ARMS[case['host']]
    shift = (int(case['image_id']) + TASKS.index(case['task'])) % len(arms)
    return arms[shift:] + arms[:shift]


class ZAPSCase:
    """Use A171's shared terminal fork, keeping each dataset's native SR map."""

    def __init__(self, case):
        self.case = case
        self.ffhq = case['dataset'] == 'ffhq'
        self.arms = arm_order(case)
        self.grid = protocol.grid()[::-1]
        self.sampler = (rt.parent.zaps.rules.configuration(case['task']) if self.ffhq
                        else p0.config(case['task']))
        self.outputs = {}

    def operator(self, case, device, mask=None, size=256, kernel=None):
        if self.ffhq:
            op = rt.parent.operator('zaps', case, device, kernel)
            if mask is not None:
                op._mask_cache = mask.to(device)
            return op
        return p0.operator(case, device, mask=mask, size=size, kernel=kernel)

    @staticmethod
    def native_arm(arm):
        return dict(zip(ARMS['zaps'], p0.ARMS))[arm]

    check_prefix = None

    def prefix_ready(self, prefix, counts):
        require(prefix['entry']['tau'].tolist() == self.grid[::-1], 'A172 ZAPS clock differs')
        return 'Shared native prefix and Adam state'

    check_suffix = staticmethod(anchor.PresetCase.check_suffix)

    def diagonal(self, arm):
        return None

    def response_update(self, arm):
        if arm != 'K1':
            return None
        steps = iter(self.grid)

        def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
            import torch

            if not self.ffhq:
                return a171_depth.depth(zaps, op, clean, q, residual, alpha, sigma, counts, cap=1)
            # Match A160's measured line solve and its original straight-through gradient.
            step_counts, trace = {}, []
            rt.native.initialize_counts(step_counts)
            with torch.no_grad():
                select = a171_depth.closed._informative
                r = select(residual.detach(), op).double()
                response = (op.H(clean.detach() + q.detach() / alpha.sqrt().clamp(min=1e-8))
                            - op.H(clean.detach()))
                d = select(response, op).double()
                dot = a171_depth.closed._dot
                scalar = rt.shrink.select(dot(r, d), dot(r, r), dot(d, d), r.numel(), sigma)
                delta = rt.k1_update(zaps.dwt, op, step_counts, trace)(
                    q.detach(), r, float(alpha), scalar, next(steps), clean.detach())
            for name in counts:
                counts[name] += step_counts[name]
            point = {key: value for key, value in trace[0].items() if key != 't'}
            return delta + (q - q.detach()), point, counts

        return update

    def verify_suffix(self, arm, trace, counts, observation):
        scalar_arm = self.native_arm('K0' if arm == 'K1' else arm)
        scalar_trace = ([dict(point, status='CLOSED_SCALAR') for point in trace]
                        if arm == 'K1' else trace)
        p0.verify_trace(scalar_arm, scalar_trace, self.grid, observation['effective_measurements'])
        if arm == 'K1':
            require(all(point['updates'] in (0, 1) for point in trace), 'A172 K1 budget exceeded')
        return sum(point.get('updates', 0) for point in trace)

    @staticmethod
    def check_quality(quality, journal, record):
        require(all(math.isfinite(value) for value in quality.values()), 'Nonfinite A172 quality')

    def retain(self, arm, output, trace):
        if self.case['representative']:
            self.outputs[arm] = output


def observation_metadata(op, truth, payload):
    import torch

    y, mask = payload['y'], payload['mask']
    with torch.no_grad():
        clean = op.H(truth).cpu()
    require(y.shape == clean.shape and y.dtype == torch.float32 and torch.isfinite(y).all(),
            'Invalid observation tensor')
    noise = y.double() - clean.double()
    if mask is not None:
        fraction = float(mask.float().mean())
        require(.28 <= fraction <= .32, f'Invalid retained mask fraction {fraction}')
        if y.ndim == 4:
            noise = noise[mask.bool().expand_as(noise)]
    rms = float(noise.square().mean().sqrt())
    require(abs(rms / .05 - 1.) <= .04, f'Invalid observation noise RMS {rms}')
    return dict(y=rt.evidence.tensor_id(y), mask=rt.masked_identity(mask),
                effective_measurements=noise.numel(), observed_noise_rms=rms)


def a160_observation(root, case, op, truth, expected_sha):
    """Prefer an A160 saved tensor, and hash-gate either source before sampling."""
    import torch

    directory = root / 'cells' / f'pigdm_{case["task"]}' / 'cases' / case['image_id']
    marker = directory / 'completed.json'
    mask = rt.mask_of(op)
    if marker.is_file():
        completed = protocol.read(marker)
        name = completed['attempt']
        require(name.startswith('attempt-') and Path(name).name == name, f'Invalid A160 marker: {marker}')
        attempt = directory / 'attempts' / name
        require(protocol.digest(attempt / 'run.json') == completed['run_sha256'],
                f'A160 run record differs: {attempt}')
        record = protocol.read(attempt / 'run.json')
        saved_path = attempt / 'observation.pt'
        require(protocol.digest(saved_path) == record['artifacts']['observation.pt'],
                f'A160 observation artifact differs: {saved_path}')
        payload = torch.load(saved_path, map_location='cpu', weights_only=True)
        source = str(saved_path)
    else:
        payload = dict(y=rt.observe(op, truth, case), mask=None if mask is None else mask.cpu())
        source = 'A160 device-seeded regeneration'
    require(rt.masked_identity(payload['mask']) == rt.masked_identity(mask), 'A160 mask differs')
    actual = rt.evidence.tensor_id(payload['y'])['sha256']
    require(actual == expected_sha, f'A160 observation hash differs for {case["key"]}: {actual} != {expected_sha}')
    return payload, source


def gallery(root, case, op, truth, payload, outputs):
    import torch
    from modules.dataset_loader import tensor_to_image

    if not case['representative']:
        return
    observation, mask = payload['y'], payload['mask']
    if mask is not None:
        if case['host'] == 'pigdm':
            with torch.no_grad():
                observation = op.Ht(observation.to(op.device)).cpu()
        observation = observation.where(mask.bool(), -1.)
    folder = root / 'representative'
    folder.mkdir(exist_ok=True)
    for name, image in dict(GT=truth, OBS=observation, **outputs).items():
        tensor_to_image(image.squeeze(0), denormalize=True).save(folder / f'{case["key"]}_{name}.png')


def zaps_case(root, folder, case, truth, model):
    import torch

    adapter = ZAPSCase(case)
    if adapter.ffhq:
        op = adapter.operator(case, model.device)
        on_device = truth.to(model.device)
        mask = rt.mask_of(op)
        payload = dict(y=rt.observe(op, on_device, case), mask=None if mask is None else mask.cpu())
        metadata = observation_metadata(op, on_device, payload)
        metadata['adjoint_error'] = rt.adjoint_gate(op, on_device)
        metadata['source'] = 'A160 device-seeded protocol'
    else:
        op = adapter.operator(case, 'cpu', size=truth.shape[-1])
        payload, _, gate = p0.observation(case, truth, op=op)
        metadata = observation_metadata(op, truth, payload)
        metadata.update(adjoint_gate=gate, source='A171/A161 CPU-seeded protocol')
    torch.save(payload, folder / 'observation.pt')
    row = p0.sample_case(case, folder, truth, payload, model, metadata, experiment=adapter)
    gallery(root, case, op, truth, payload, adapter.outputs)
    return row


def pigdm_case(root, folder, case, truth, model, wave, args, archived):
    import torch

    grid, active, _ = rt.panel.schedule('pigdm')
    cfg = dict(host='pigdm', task=case['task'], size=256, grid=grid, positions=list(active))
    op = rt.parent.operator('pigdm', case, model.device, None)
    on_device = truth.to(model.device)
    payload, source = a160_observation(args.a160_root, case, op, on_device, archived['y_sha256'])
    meta = observation_metadata(op, on_device, payload)
    meta.update(source=source, a160_match=True, adjoint_error=rt.adjoint_gate(op, on_device))
    torch.save(payload, folder / 'observation.pt')
    order = arm_order(case)
    row = dict(case=case, observation=meta, arms={}, order=list(order), status='running')
    record = folder / 'run.json'
    write(record, row)
    pairing, outputs = None, {}
    for arm in order:
        native_arm = 'BASE' if arm == 'BASE' else 'OURS'
        beta = .5 if arm == 'damped_05' else 1.

        def sample():
            return rt.reconstruct(cfg, case, native_arm, model, wave, payload['y'].to(model.device),
                                  meta['mask'], None, counts, relaxation=beta)

        with rt.counted(model) as counts:
            (output, state, trace), seconds = rt.clock.clocks(torch.cuda.synchronize, sample)
        require(state['entry'] and (pairing is None or pairing == state), 'PiGDM paired RNG or input differs')
        pairing = state
        scores = rt.a154.bridge.output_metrics(output, truth)['quality']
        quality = {key: float(scores[key]) for key in METRICS}
        require(all(math.isfinite(val) for val in quality.values()), 'Nonfinite PiGDM quality')
        row['arms'][arm] = dict(metrics=quality, method_equivalent_seconds=seconds,
                               counts=counts, relaxation=beta, pairing=pairing)
        write(folder / f'{arm}_trace.json', trace)
        write(record, row)
        if case['representative']:
            outputs[arm] = output
        print('A172', case['key'], arm, quality, f'{seconds:.2f}s', flush=True)
    gallery(root, case, op, truth, payload, outputs)
    row['status'] = 'complete'
    write(record, row)
    return row


def paired_row(row, archived):
    case = row['case']
    cols = {key: case[key] for key in ('study', 'dataset', 'host', 'task', 'image_id',
                                     'image_sha256', 'sigma', 'seed', 'measurement_seed')}
    mask = row['observation']['mask']
    cols.update(observation_sha256=row['observation']['y']['sha256'],
                mask_sha256=None if mask is None else mask['sha256'],
                mask_seed=None if mask is None else
                case['kernel_seed' if case['host'] == 'pigdm' else 'mask_seed'],
                observation_source=row['observation']['source'], prefix_seconds=row.get('prefix_seconds'))
    for arm, result in row['arms'].items():
        for metric in METRICS:
            cols[f'{arm}_{metric}'] = float(result['metrics'][metric])
        cols[f'{arm}_seconds'] = result['method_equivalent_seconds']
    for arm in ARMS[case['host']][1:]:
        for metric in METRICS:
            cols[f'{arm}_delta_{metric}'] = cols[f'{arm}_{metric}'] - cols[f'BASE_{metric}']
    if archived is not None:
        cols.update({f'a160_K1_delta_{metric}': value for metric, value in archived['delta'].items()})
    return cols


def write_report(root, rows, pin, seconds, active, error=None):
    complete = len(rows) == 60 and error is None
    status = 'complete' if complete else 'incomplete'
    lines = [f'A172 | {status} | {len(rows)}/60 cases | pin={pin}', f'Wall {seconds:.1f}s']
    if error is not None:
        lines.append(f'Failed at {active}: {error!r}')
    for group in IDS:
        dataset, host = group.split('_')
        for task in TASKS:
            selected = [row for row in rows if (row['dataset'], row['host'], row['task']) == (dataset, host, task)]
            lines.append(f'{group}/{task} | {len(selected)}/10')
            if not selected:
                continue
            base, first, second = ARMS[host]
            for arm in (base, first, second):
                qualities = ' '.join(f'{m}={mean(r[f"{arm}_{m}"] for r in selected):.6f}' for m in METRICS)
                lines.append(f'  {arm} {qualities} mean_s={mean(r[f"{arm}_seconds"] for r in selected):.2f}')
            for candidate, control in ((first, base), (second, base), (second, first)):
                for metric in METRICS:
                    deltas = [row[f'{candidate}_{metric}'] - row[f'{control}_{metric}'] for row in selected]
                    sign = -1 if metric == 'lpips' else 1
                    wins = sum(sign * value > 0 for value in deltas)
                    ties = deltas.count(0.)
                    line = (f'  {candidate} vs {control} {metric} mean={mean(deltas):+.6f} '
                            f'median={median(deltas):+.6f} wins={wins}/{len(deltas)} ties={ties}')
                    if len(deltas) > 1:
                        leave_one_out = [(sum(deltas) - value) / (len(deltas) - 1) for value in deltas]
                        line += f' leave-one-out=[{min(leave_one_out):+.6f},{max(leave_one_out):+.6f}]'
                    lines.append(line)
            if host == 'pigdm':
                prior = ' '.join(f'{m}={mean(r[f"a160_K1_delta_{m}"] for r in selected):+.6f}'
                                 for m in METRICS)
                full = mean(r['K1_delta_lpips'] for r in selected)
                damped = mean(r['damped_05_delta_lpips'] for r in selected)
                recovery = mean(r['damped_05_delta_psnr'] for r in selected)
                lines.append(f'  Historical A160 K1 vs BASE {prior}')
                retention = (f'LPIPS improvement retained vs full={damped / full:.1%}'
                             if full < 0 else 'full LPIPS gain absent')
                lines.append(f'  Damped PSNR positive={recovery > 0} | {retention}')
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        temporary = root / 'paired_per_image.csv.tmp'
        with temporary.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(root / 'paired_per_image.csv')
    summary = root / 'SUMMARY.txt.tmp'
    summary.write_text('\n'.join(lines) + '\n')
    summary.replace(root / 'SUMMARY.txt')


def run(args):
    import torch
    from torchvision.models import AlexNet_Weights
    from modules.diffusion_model import FFHQDiffusionModel, ImageNetDiffusionModel
    from modules.wavelet import OrthogonalDWT2D
    from utils.a67_model_freeze import frozen_network
    from utils.current_score_runtime_r2 import input_vjp_parameters
    from utils.historical_ffhq_runtime import precision

    start = perf_counter()
    rows, active = [], 'input qualification'
    try:
        require(shutil.disk_usage(args.root).free >= 4 * 1024**3,
                'A172 needs 4 GiB for paired observations, shared prefixes and reconstructions')
        identity = delivery.code_identity()
        require(identity['commit'] == args.pin and all(
            delivery.git('merge-base', ancestor, args.pin) == ancestor for ancestor in (A171_PIN, A160_PIN)
        ), 'A172 requires the pinned release with both experiment ancestors')
        reference = protocol.read(REFERENCE)
        cases = prepare_cases(args, reference)
        checkpoint_paths = dict(ffhq=args.ffhq_checkpoint, imagenet=args.imagenet_checkpoint)
        checkpoints = {dataset: p0.file_id(path, protocol.CHECKPOINTS[dataset]['sha256'])
                       for dataset, path in checkpoint_paths.items()}
        model_library = p0.model_library(protocol.read(p0.EVIDENCE))
        alexnet_name = AlexNet_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
        alexnet = p0.file_id(Path(torch.hub.get_dir()) / 'checkpoints' / alexnet_name)
        require(alexnet['sha256'].startswith('7be5be79'), 'Cached AlexNet weights differ')
        rt.shared.rules.verify('A84')
        devices = {dataset: delivery.admitted(args.gpu, dataset) for dataset in checkpoints}
        write(args.root / 'resolved_config.json',
              dict(code=identity, checkpoints=checkpoints, model_library=model_library, devices=devices,
                   cases=cases, a160_reference=p0.file_id(REFERENCE), alexnet=alexnet, relaxation=.5,
                   precision='LEGACY_IEEE'))
        with precision('LEGACY_IEEE'):
            for dataset, model_class in (('ffhq', FFHQDiffusionModel), ('imagenet', ImageNetDiffusionModel)):
                active = f'{dataset} model load'
                model = model_class(checkpoints[dataset]['path'], device='cuda:0')
                require(all(p.dtype == torch.float32 for p in model.model.parameters()), 'Expected FP32 model')
                wave = OrthogonalDWT2D(wave='db4', level=3).to(model.device) if dataset == 'ffhq' else None
                with frozen_network(model.model):
                    for case in (row for row in cases if row['dataset'] == dataset):
                        active = case['key']
                        require(protocol.digest(case['image']) == case['image_sha256'], f'Input changed: {active}')
                        folder = args.root / 'cases' / active
                        folder.mkdir(parents=True)
                        truth = rt.load_truth(case['host'], case['image'])
                        archived = None
                        if case['host'] == 'zaps':
                            row = zaps_case(args.root, folder, case, truth, model)
                        else:
                            archived = reference['controls'][case['task']][case['image_id']]
                            with input_vjp_parameters(model.model):
                                row = pigdm_case(args.root, folder, case, truth, model, wave, args, archived)
                        rows.append(paired_row(row, archived))
                        write_report(args.root, rows, args.pin, perf_counter() - start, active)
                        print(f'A172 completed {len(rows)}/60 {active}', flush=True)
                del model, wave
                gc.collect()
                torch.cuda.empty_cache()
    except BaseException as error:
        write_report(args.root, rows, args.pin, perf_counter() - start, active, error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--pin', required=True)
    parser.add_argument('--gpu', required=True)
    for name, default in {
        'ffhq-dir': a160.IMAGES,
        'imagenet-dir': p0.a114.DATA,
        'ffhq-checkpoint': protocol.CHECKPOINTS['ffhq']['path'],
        'imagenet-checkpoint': protocol.CHECKPOINTS['imagenet']['path'],
        'a160-root': SERVER_RESULTS / 'diag_a160_v2',
    }.items():
        flag = 'A172_' + name.upper().replace('-', '_')
        parser.add_argument('--' + name, type=Path, default=os.getenv(flag, default))
    run(parser.parse_args())


if __name__ == '__main__':
    main()
