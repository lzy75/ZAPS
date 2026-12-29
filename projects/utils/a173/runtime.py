"""A173 adapters. No shared files, sampler defaults or archived tensors are changed."""
from collections import Counter
from contextlib import contextmanager
import gc
import importlib.metadata
import math
import os
from pathlib import Path
from time import monotonic
import subprocess

from . import accounting, archive, link
from unittest.mock import patch

from utils import diag_a172_holdout_pigdm as parent
from utils import a156_frozen_scalar_runtime as target
from .plan import (BASE, BUDGETS, CARD, IMAGE_SHA, KERNEL_SHA, METRICS, PROJECTS,
                   RESULTS, digest, identity, mad, require, sigma_used)

rt, p0, protocol = parent.rt, parent.p0, parent.protocol
write = protocol.write
TENSOR = target.tensor_id


def gram(zaps, q, clean, residual, alpha, used, off):
    """Same expression and FP32 response as the original shared suffix."""
    closed = parent.a171_depth.closed
    r = closed._informative(residual, zaps.A).double()
    d = closed._informative(zaps.A.H(clean+q/alpha.sqrt().clamp(min=1e-8)) -
                            zaps.A.H(clean), zaps.A).double()
    dot = closed._dot
    inputs = (dot(r, d), dot(r, r), dot(d, d), r.numel())
    return r, target.select_target('one' if off else 'original', *inputs, used)


class Fork(parent.ZAPSCase):
    """A172 shared-prefix experiment API. A171 cap is the only depth variable."""

    def __init__(self, case, estimate):
        self.case = case
        self.ffhq = case['dataset'] == 'ffhq'
        self.arms = case['arms']
        self.grid = protocol.grid()[::-1]
        self.sampler = sampler(case)
        self.outputs, self.estimate, self.work = {}, estimate, {}

    def native_arm(self, arm):
        # The legacy scalar branch reads rules.SIGMA=.05. For other sigmas
        # bind the same scalar calculation to the explicit response hook.
        if arm == 'BASE':
            return p0.ARMS[0]
        if arm == 'K0' and self.case['sigma'] == .05:
            return p0.ARMS[1]
        return p0.ARMS[2]

    def response_update(self, arm):
        if self.native_arm(arm) != p0.ARMS[2]:
            return None
        sigma = self.case['sigma']
        used = sigma_used(arm, sigma, self.estimate)
        steps = iter(self.grid)

        def update(zaps, op, clean, q, residual, alpha, _legacy_sigma, counts, *, clean_response):
            import torch
            if not self.ffhq:
                return parent.a171_depth.depth(zaps, op, clean, q, residual, alpha,
                                               used, counts, cap=int(arm[1:]))
            with torch.no_grad():
                r, scalar = gram(zaps, q.detach(), clean.detach(), residual.detach(),
                                 alpha, used if used is not None else sigma, arm == 'OFF')
                if arm != 'K0':
                    scratch, trace = {}, []
                    rt.native.initialize_counts(scratch)
                    delta = rt.k1_update(zaps.dwt, op, scratch, trace)(
                        q.detach(), r, float(alpha), scalar, next(steps), clean.detach())
                    for key in counts:
                        counts[key] += scratch[key]
                    point = {k: v for k, v in trace[0].items() if k != 't'}
            if arm == 'K0':
                return scalar['gamma']*q, dict(status='CLOSED_SCALAR', scalar=scalar), counts
            return delta + (q-q.detach()), point, counts

        return update

    def first_gram(self, point):
        # Compare the common input, not the intentionally changed target.
        row = point['scalar']
        if not row['resolved']:
            return dict(resolved=False, reason=row['reason'], noise_energy=0., weight=0., gamma=0.)
        return rt.shrink.select(row['residual_response_dot'], row['residual_energy'],
                                row['response_energy'], self.dimension, self.case['sigma'])

    def verify_suffix(self, arm, trace, counts, observation):
        n = self.dimension = observation['effective_measurements']
        if arm == 'BASE':
            return p0.verify_trace(p0.ARMS[0], trace, self.grid, n)
        require([p['t'] for p in trace] == self.grid and
                [p['next_t'] for p in trace] == self.grid[1:]+[-1], 'Suffix grid mismatch')
        used = sigma_used(arm, self.case['sigma'], self.estimate)
        for j, point in enumerate(trace):
            row = point['scalar']
            require(point['step'] == j, 'Non-sequential suffix')
            if arm == 'OFF':
                require(row['weight'] == 1 and row['noise_energy'] == 0, 'Unshrunk path lost')
            else:
                require(row['noise_energy'] == n*used*used, 'Wrong sigma_hat or dimension')
            if row['resolved']:
                expected = target.select_target('one' if arm == 'OFF' else 'original',
                    row['residual_response_dot'], row['residual_energy'], row['response_energy'],
                    n, self.case['sigma'] if used is None else used)
                require(row == expected, 'Controller ignored registered target')
            else:
                require(row['gamma'] == 0, 'Nonzero unresolved scalar')
            if arm == 'K0':
                require(point['status'] == 'CLOSED_SCALAR', 'Invalid K0')
            elif self.ffhq:
                require(point['updates'] in (0, 1), 'FFHQ K1 exceeded')
            else:
                k, cap = point['updates'], int(arm[1:])
                require(point['cap'] == cap and 0 <= k <= cap and len(point['proxy']) == k+1
                        and len(point['step_sizes']) == k and point['measurements'] == n
                        and ((point['stop'] == 'budget_exhausted') == (k == cap))
                        and all(math.isfinite(x) and x > 0 for x in point['step_sizes']),
                        'Invalid depth trace')
        updates = sum(p.get('updates', 0) for p in trace)
        self.work[arm] = dict(updates=updates,
            zero_weight_fraction=sum(p['scalar']['weight'] == 0 for p in trace)/len(trace),
            stops=dict(Counter(
            p.get('stop', p.get('status', 'K1')) for p in trace)))
        return updates


def sampler(case):
    if case['host'] != 'zaps':
        return None
    return (rt.parent.zaps.rules.configuration(case['task']) if case['dataset'] == 'ffhq'
            else p0.config(case['task']))


def native_config(case, dps):
    host, task = case['host'], case['task']
    grid, positions, _ = rt.panel.schedule(host)
    cfg = dict(host=host, task=task, size=256, grid=grid, positions=list(positions))
    if host == 'dps':
        cfg.update(sampler=dps[0], ps_scale=dps[1][task], dps_root='DPS')
    require(len(grid) == BUDGETS[host][0] and len(positions) == len(grid)//10,
            'A160 late window mismatch')
    return cfg


@contextmanager
def selector(off, expected):
    """Intercept only this serial A160 reconstruction. Keep its K1 solver fixed."""
    seen = []

    def select(dot, r2, d2, count, sigma):
        require(sigma == .05, 'Native sigma changed')
        row = target.select_target('one' if off else 'original', dot, r2, d2, count, sigma)
        seen.append(row['weight'])
        return row

    with patch.object(rt.shrink, 'select', select):
        yield seen
    require(len(seen) == expected and (not off or all(x == 1 for x in seen)),
            'Native selector coverage mismatch')


def independent(initial, noise):
    # Use identical encodings, including on the common prefix for compressed observations.
    n = min(initial.numel(), noise.numel())
    a, b = (TENSOR(x.detach().reshape(-1)[:n])['sha256'] for x in (initial, noise))
    require(n > 0 and a != b, 'Measurement and sampler use the same random stream')
    return dict(compared=n, initial_sha256=a, noise_sha256=b)


def native_pair(case, model, wave, cfg, op, truth, payload, meta, kernel, folder):
    import torch
    pairing, arms, outputs = None, {}, {}
    phases = {}
    for arm in case['arms']:
        mode = 'BASE' if arm == 'BASE' else 'OURS'
        y = payload['y'].to(model.device)
        require(TENSOR(y) == meta['y'], 'y changed')
        def sample():
            return rt.reconstruct(cfg, case, mode, model, wave, y, meta['mask'], kernel, counts)
        expected = 0 if mode == 'BASE' else len(cfg['grid'])
        def check(_module, args):
            if counts['forward_attempts'] == 1:
                streams = independent(args[0], payload['standard_noise'])
                require(meta.setdefault('streams',streams) == streams, 'Native initial state differs')
        try:
            with selector(arm == 'OFF', expected) as weights, rt.counted(model) as counts, \
                 model.model.register_forward_pre_hook(check):
                phases[arm] = counts
                (out, state, trace), seconds = rt.clock.clocks(torch.cuda.synchronize, sample)
        finally:
            # A failed first arm has no completed output. Keep its partial phase ledger.
            write(folder/'run.json', dict(case=case, observation=meta, arms=arms,
                                         phase=arm, pairing=pairing, counts=phases))
        require(TENSOR(y) == meta['y'] and state['entry'] and (pairing is None or pairing == state),
                'Pair entry, RNG or observation mismatch')
        pairing = state
        started = monotonic()
        quality = rt.a154.bridge.output_metrics(out, truth)['quality']
        with torch.no_grad():
            view = rt.panel.parent.ObservedResponse(op)
            fitted = view.H(out.to(model.device))  # sets the active DPS mask
            observed = y if view.selected is None else y[view.selected]
            rmse = float((fitted.double()-observed.double()).square().mean().sqrt())
        arms[arm] = dict(**{k: float(quality[k]) for k in METRICS}, seconds=seconds,
                         work=dict(zero_weight_fraction=weights.count(0)/len(weights) if weights else None),
                         evaluation_seconds=monotonic()-started,
                         physical_rmse=rmse, updates=sum(x['updates'] for x in trace),
                         actions=rt.operation_ledger(cfg, mode, counts), counts=counts)
        write(folder / (arm+'_trace.json'), dict(weights=weights, trace=trace))
        torch.save(out, folder / (arm+'.pt'))
        if case['representative']:
            outputs[arm] = out
        write(folder/'run.json', dict(case=case, observation=meta, arms=arms, phase=arm,
                                     pairing=pairing, counts=phases))
    return arms, pairing, outputs

def observe(case, truth, device, kernel):
    """One immutable measurement per image-task. The model never sees ground truth."""
    import torch
    archive.check_protocol(case)
    if case['dataset'] == 'imagenet':
        require(truth.device.type == 'cpu' and case['sigma'] == p0.SIGMA,
                'ImageNet requires CPU input and fixed true sigma')
        op = p0.operator(case, 'cpu', kernel=kernel)
        payload, _, gate = p0.observation(case, truth, op=op)
        noise = payload['standard_noise']
        clean = payload['mean']
    else:
        op = rt.parent.operator(case['host'], case, device, kernel)
        x = truth.to(device)
        gate = dict(adjoint_error=rt.adjoint_gate(op, x))
        with torch.no_grad():
            clean = op.H(x)
            rt.shared.seed(case['measurement_seed'])
            noise = torch.randn_like(clean)
            y = (clean + case['sigma'] * noise).cpu()
            clean, noise = clean.cpu(), noise.cpu()
        mask = rt.mask_of(op)
        payload = dict(y=y, mask=None if mask is None else mask.cpu(), standard_noise=noise)
    y, mask = payload['y'], payload['mask']
    error = y.double()-clean.double()
    require(y.dtype == torch.float32 and torch.isfinite(y).all() and
            (error-case['sigma']*noise.double()).abs().max() <= 5e-7, 'Wrong observation')
    require((mask is not None) == (case['task'] == 'inpainting'), 'Mask missing or unexpected')
    if mask is not None:
        require(.28 <= float(mask.float().mean()) <= .32 and ((mask == 0)|(mask == 1)).all(),
                'Bad mask')
        if y.ndim == 4:
            error = error[mask.bool().expand_as(y)]
    rms = float(error.square().mean().sqrt())
    require(abs(rms/case['sigma'] - 1) <= .04, 'Noise RMS gate')
    origin = 'cpu' if case['dataset'] == 'imagenet' else str(x.device)
    blur = case['measurement_protocol'] == archive.BLUR_PROTOCOL
    if blur:
        require(y.device.type == noise.device.type == op.kernel.device.type == 'cpu',
                'Wrong ImageNet blur measurement device')
    return op, payload, dict(y=TENSOR(y), mask=rt.masked_identity(mask),
                             measurement_protocol=case['measurement_protocol'], generation_device=origin,
                             key=case['key'], image_sha256=case['image_sha256'], sigma=case['sigma'],
                             measurement_seed=case['measurement_seed'], seed=case['seed'],
                             truth_sha256=TENSOR(truth)['sha256'],
                             kernel_sha256=TENSOR(op.kernel)['sha256'] if blur else None,
                             standard_noise=TENSOR(noise), observed_noise_rms=rms,
                             effective_measurements=error.numel(), gate=gate)


def check_measurement(case, payload, meta, controls=()):
    archive.check_protocol(case)
    actual = TENSOR(payload['y'])
    require(all(meta[k] == case[k] for k in ('measurement_protocol','measurement_seed','seed',
                                               'sigma','key','image_sha256')) and
            (case['dataset'] != 'imagenet' or meta['generation_device'] == 'cpu') and
            actual == meta['y'] and TENSOR(payload['standard_noise']) == meta['standard_noise'] and
            rt.masked_identity(payload['mask']) == meta['mask'],
            f"Prepared measurement changed: {case['key']} {meta['generation_device']} typed "
            f"expected={meta['y']['sha256']} actual={actual['sha256']}")
    for ref in controls:
        link.measurement(case, meta, ref['observation'])


def sample(case, model, wave, truth, kernel, cfg, folder, references=None, controls=(), prepared=None):
    counts = dict(forward_attempts=0, forwards=0)
    def before(*args):
        counts['forward_attempts'] += 1
    def after(*args):
        counts['forwards'] += 1
    with model.model.register_forward_pre_hook(before,prepend=True), model.model.register_forward_hook(after):
        try:
            return _sample(case, model, wave, truth, kernel, cfg, folder, references, controls, prepared)
        finally:
            write(folder/'observed.json', counts)


def _sample(case, model, wave, truth, kernel, cfg, folder, references, controls, prepared):
    import torch
    require(case['seed'] != case['measurement_seed'], 'Measurement seed alias')
    if prepared is None:
        op, payload, meta = observe(case, truth, model.device, kernel)
        if references is not None:
            meta['historical_y'] = archive.compare(case, payload, references[case['key']])
    else:
        payload, meta, frozen = prepared
        require(identity(meta) == frozen and TENSOR(truth)['sha256'] == meta['truth_sha256'],
                'Measurement or image differs from preflight: '+case['key'])
        # ZAPS constructs its own operator per phase. Only native evaluation needs this instance.
        op = None if case['host'] == 'zaps' else rt.parent.operator(case['host'],case,model.device,kernel)
    check_measurement(case, payload, meta, controls)
    torch.save(payload, folder / 'observation.pt')
    estimate = mad(payload['y'].numpy()) if 'MAD' in case['arms'] else None
    prefix = None
    if case['host'] == 'zaps':
        adapter = Fork(case, estimate)
        def check(_zaps, _y, initial, _adam):
            streams = independent(initial, payload['standard_noise'])
            for ref in controls:
                require(ref['pairing']['initial_noise'] == p0.tensor_id(initial), 'Shared initial changed')
            require(meta.setdefault('streams',streams) == streams, 'ZAPS initial state changed')
        adapter.check_prefix = check
        row = p0.sample_case(case, folder, truth, payload, model, meta, kernel=kernel,
                             experiment=adapter)
        require(row['status'] == 'complete', 'ZAPS suffix incomplete')
        pairing, outputs = row['pairing'], adapter.outputs
        prefix = dict(counts=row['counts']['prefix'], seconds=row['prefix_seconds'])
        arms = {}
        for name, r in row['arms'].items():
            arms[name] = dict(**r['metrics'], seconds=r['method_equivalent_seconds'],
                              evaluation_seconds=r['metric_seconds'],
                              suffix_seconds=r['suffix_seconds'], counts=row['counts'][name],
                              updates=r['accepted_direction_steps'], work=adapter.work.get(name))
    else:
        arms, pairing, outputs = native_pair(case, model, wave, cfg, op, truth,
                                             payload, meta, kernel, folder)
    require(TENSOR(payload['y']) == meta['y'] and rt.masked_identity(payload['mask']) == meta['mask'],
            'Measurement mutated')
    for name, arm in arms.items():
        arm.update(sigma_hat=sigma_used(name, case['sigma'], estimate),
                   observation_sha256=meta['y']['sha256'], pairing_sha256=identity(pairing))
    parent.gallery(folder, case, op, truth, payload, outputs)
    return dict(status='complete', observation=meta, arms=arms, pairing=pairing,
                mad=estimate, prefix=prefix)


BACKBONE = '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
CALIBRATION = 'df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'


def metric_assets():
    import lpips
    import torch
    from torchvision.models import AlexNet_Weights
    filename = AlexNet_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
    p0.file_id(Path(torch.hub.get_dir())/'checkpoints'/filename, BACKBONE)
    p0.file_id(Path(lpips.__file__).parent/'weights/v0.1/alex.pth', CALIBRATION)


def device_id(info):
    import torch
    driver = subprocess.check_output(['nvidia-smi','--id='+info['uuid'],
        '--query-gpu=driver_version','--format=csv,noheader,nounits'],text=True,timeout=20).strip()
    cudnn = torch.backends.cudnn.version()
    require(driver and cudnn, 'Missing CUDA driver or cuDNN')
    fields = ('uuid','torch_device','cuda_build','python','platform_node','torch_threads')
    return dict(driver=driver, cudnn=cudnn, **{k:info[k] for k in fields})


class Production:
    def __init__(self, root, pin, gpu):
        self.root, self.pin, self.gpu = root, pin, gpu
        self.loaded = self.model = self.wave = None
        self.paths, self.configs, self.checkpoints = {}, {}, {}
        self.controls = []

    def set_references(self, case, parent, levels):
        self.controls = [parent[2][link.keys(case)[2]]] if parent else []
        other = levels.get((case['task'], case['image_id']))
        if other is not None:
            self.controls.append(other)

    def qualify(self, cases):
        import numpy as np
        import torch
        from PIL import Image

        code = parent.delivery.code_identity()
        require(code['commit'] == self.pin and parent.delivery.git('merge-base', BASE, self.pin) == BASE,
                'Unpinned code or missing A172 parent')
        accounting.admit(self.root, cases)
        self.references = archive.historical(cases)
        kernel = p0.file_id(os.getenv('A173_KERNEL', str(parent.a160.A102/'motion_kernel.npy')), KERNEL_SHA)
        self.kernel = np.load(kernel['path'], allow_pickle=False)
        require(self.kernel.shape == (61, 61) and self.kernel.dtype == np.float32 and
                np.isfinite(self.kernel).all() and self.kernel.min() >= 0 and self.kernel.sum() > 0,
                'Motion kernel changed')
        libs = p0.model_library(protocol.read(p0.EVIDENCE))
        dps = parent.a160.dps_config() if cases[0]['host'] == 'dps' else None
        if cases[0]['host'] == 'pigdm':
            rt.shared.rules.verify('A84')
        assets, tensors, devices = {}, set(), {}
        for c in cases:
            archive.check_protocol(c)
            ds, host, image_id = c['dataset'], c['host'], c['image_id']
            if ds not in self.checkpoints:
                ck = protocol.CHECKPOINTS[ds]
                self.checkpoints[ds] = p0.file_id(os.getenv('A173_'+ds.upper()+'_CHECKPOINT',
                                                           ck['path']), ck['sha256'])
            if c['cell'] not in self.configs:
                if host == 'zaps':
                    self.configs[c['cell']] = dict(grid=protocol.grid()[::-1], sampler=sampler(c))
                else:
                    self.configs[c['cell']] = native_config(c, dps)
                    adapter = rt.native_adapter(host, c['task'])
                    require(adapter.policy is rt.shrink, 'Unexpected native selector')
                    rt.panel.native_instrument(adapter, host, self.configs[c['cell']]['positions'],
                                               (), None, None)
            key = ds+'_'+image_id
            if key in assets:
                continue
            default = parent.a160.IMAGES if ds == 'ffhq' else p0.a114.DATA
            directory = Path(os.getenv('A173_'+ds.upper()+'_DIR', default))
            asset = parent.image_file(directory, image_id, ds)
            require(asset['sha256'] == c['image_sha256'], 'Image bytes differ: '+key)
            with Image.open(asset['path']) as img:
                require(img.size == (256, 256) and img.format == 'PNG', 'Invalid input PNG')
                img.verify()
            truth = rt.load_truth(host, asset['path'])
            fingerprint = TENSOR(truth)
            require(tuple(truth.shape) == (1, 3, 256, 256) and truth.dtype == torch.float32
                    and truth.abs().max() <= 1 and fingerprint['sha256'] not in tensors,
                    'Duplicate or invalid RGB input')
            tensors.add(fingerprint['sha256'])
            assets[key] = dict(**asset, tensor=fingerprint)
            self.paths[key] = asset['path']
        metric_assets()
        metric = dict(backbone=BACKBONE, calibration=CALIBRATION,
                      code_sha256=digest(PROJECTS/'utils/metrics.py'))
        for ds in self.checkpoints:
            devices[ds] = parent.delivery.admitted(self.gpu, ds)
        write(self.root/'admission.json', devices)
        self.uuid = devices[cases[0]['dataset']]['uuid']
        versions = {p: importlib.metadata.version(p) for p in
                    ('torch', 'torchvision', 'numpy', 'Pillow', 'scipy', 'scikit-image', 'lpips','PyWavelets')}
        device = devices[cases[0]['dataset']]
        return dict(code=code, card_sha256=digest(CARD), manifest_sha256=IMAGE_SHA,
                    evidence=RESULTS, history_sha256=archive.SHA, history_sources=archive.SOURCES,
                    blur_policy_sha256=archive.POLICY_SHA,
                    assets=assets, checkpoints=self.checkpoints,
                    model_library=libs, kernel=kernel, metrics=metric, versions=versions,
                    measurement_domain='unclipped y in model [-1,1] units',
                    mask='RGB shared retain 0.30, PiGDM seed=kernel_seed, else mask_seed',
                    motion_sha256=KERNEL_SHA, gaussian='61x61 sigma=3, PiGDM circular',
                    sr='4x Resizer, FFHQ native legacy, exact physical Ht, PiGDM avg_pool2d',
                    feedback='full native scalar, t<=99 native K1, ZAPS final 30',
                    device=device_id(device),
                    precision='LEGACY_IEEE', controllers=self.configs, cases=cases)

    def prepare(self, cases, config, parent, ready, device='cuda:0'):
        """Admit the whole pending batch before loading the score network. Generate y once."""
        from utils.historical_ffhq_runtime import precision
        self.prepared = {}
        seals, levels = {}, {}
        previous = config.get('measurements')
        with precision('LEGACY_IEEE'):
            for c in cases:
                key = c['key']
                if key in ready:
                    meta = ready[key]['observation']
                    seal = identity({k:v for k,v in meta.items() if k != 'streams'})
                else:
                    image = c['dataset']+'_'+c['image_id']
                    truth = rt.load_truth(c['host'], self.paths[image])
                    require(TENSOR(truth) == config['assets'][image]['tensor'], 'Input changed: '+key)
                    kernel = self.kernel if c['task'] == 'motion_deblur' else None
                    _, payload, meta = observe(c, truth, device, kernel)
                    check_measurement(c, payload, meta)
                    meta['historical_y'] = archive.compare(c, payload, self.references[key],
                                                           device=meta['generation_device'])
                    seal = identity(meta)
                    self.prepared[key] = payload, meta, seal
                if previous is not None:
                    require(previous.get(key) == seal, f"Measurement drift: {key} "
                            f"expected={previous.get(key)} actual={seal}")
                if parent:
                    link.measurement(c, meta, parent[2][link.keys(c)[2]]['observation'])
                if c['batch'] == 'P2':
                    group = (c['task'],c['image_id'])
                    if group in levels:
                        link.measurement(c, meta, levels[group])
                    levels[group] = meta
                seals[key] = seal
        return seals

    def __call__(self, case, folder):
        import torch
        from contextlib import ExitStack
        from modules.diffusion_model import FFHQDiffusionModel, ImageNetDiffusionModel
        from modules.wavelet import OrthogonalDWT2D
        from utils.a67_model_freeze import frozen_network
        from utils.current_score_runtime_r2 import input_vjp_parameters
        from utils.historical_ffhq_runtime import precision

        ds, host = case['dataset'], case['host']
        path = self.paths[ds+'_'+case['image_id']]
        require(digest(path) == case['image_sha256'], 'Changed input')
        truth = rt.load_truth(host, path)
        # Defer even the CPU LPIPS smoke forward until the whole measurement pass succeeds.
        if self.loaded is None:
            metric = p0.metric_gate(truth)
            require(metric['backbone']['sha256'] == BACKBONE and
                    metric['calibration']['sha256'] == CALIBRATION, 'Metric assets changed')
            write(folder/'metric_smoke.json', metric)
        with precision('LEGACY_IEEE'), ExitStack() as stack:
            load_seconds = 0.
            if ds != self.loaded:
                start = monotonic()
                self.model = self.wave = None
                gc.collect()
                torch.cuda.empty_cache()
                cls = FFHQDiffusionModel if ds == 'ffhq' else ImageNetDiffusionModel
                ck = self.checkpoints[ds]
                require(digest(ck['path']) == ck['sha256'], 'Changed model')
                self.model = cls(ck['path'], device='cuda:0')
                require(all(p.dtype == torch.float32 for p in self.model.model.parameters()), 'Need FP32')
                if host != 'zaps':
                    self.wave = OrthogonalDWT2D(wave='db4', level=3).to(self.model.device)
                self.loaded = ds
                torch.cuda.synchronize()
                load_seconds = monotonic()-start
            stack.enter_context(frozen_network(self.model.model))
            if host != 'zaps':
                stack.enter_context(rt.native.dps_reference_scope())
                stack.enter_context(input_vjp_parameters(self.model.model))
            kernel = self.kernel if case['task'] == 'motion_deblur' else None
            torch.cuda.reset_peak_memory_stats()
            with rt.a154.confirmed.gpu_samples(self.uuid) as samples:
                try:
                    result = sample(case, self.model, self.wave, truth, kernel,
                                    self.configs[case['cell']], folder, self.references, self.controls,
                                    self.prepared.pop(case['key']))
                finally:
                    write(folder/'load.json', samples)
            result['timing_status'] = rt.a154.confirmed.timing_status(samples)
            result['model_load_seconds'] = load_seconds
            result['case_peak_bytes'] = dict(allocated=torch.cuda.max_memory_allocated(),
                                             reserved=torch.cuda.max_memory_reserved())
            write(folder/'load.json', samples)
            return result
