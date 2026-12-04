"""A161 P1 frozen A152/A154 inputs and same-batch execution presets."""
import hashlib
import importlib
import math
from pathlib import Path
from unittest.mock import patch

from utils import diag_a154_depth_holdout_sr_audit as a154
from utils import paper_clock_alignment as io

PROJECTS = Path(__file__).resolve().parents[1]
BASE = '2a5932525c5933547c374c81c928bffcf9de15f6'
ARCHIVE = '6adfc872b8041a8f016056169421d7d3185eb475'
CARD_SHA = '0897954246c05803c6c822de1b3cb98ed477bde38edcb66783a3996fa1d55605'
EVIDENCE = PROJECTS/'reports/20261204_a161_p1/parent_evidence_v1.json'
TASKS = ('gaussian_deblur', 'motion_deblur')
IDS = tuple(f'{i:05d}' for i in range(20,30))
PRESETS = {'pigdm-k1':('pigdm', ('SCALAR','K1')),
           'pigdm':('pigdm', ('SCALAR','K1','K2','K8','K12')),
           'dps':('dps', ('SCALAR','K1','K4','K8','K12'))}
REPLAY_LIMIT = a154.REPLAY_LIMIT
A154_EXECUTION = '137a5daa90769e964bf3883d2ca7d8871bf9d33c'
A154_ENTRY_SHA = '6ca35885ac35fb081ee2b591b878e9db0ac74a39ea85ff8d155eea4eb5064d76'
A152_SOURCE = '27db34796b271eea442d7655ab7b374dd9e37090'
GUIDED_PLAN = PROJECTS/'reports/20261028_a62_received/plan.json'


def asset(path, expected=None):
    path = Path(path).resolve()
    io.require(path.is_file(), f'Missing read-only P1 input: {path}')
    digest = io.digest(path)
    io.require(expected is None or digest==expected, f'P1 input SHA-256 mismatch: {path}')
    return dict(path=str(path), sha256=digest)


def tensor_id(value):
    array = value.detach().cpu().contiguous().numpy()
    return dict(sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                shape=list(array.shape), dtype=str(array.dtype))


def expected_budget(host, arms):
    steps = len(a154.panel.schedule(host)[0])
    return dict(formal=2*len(IDS)*len(arms)*steps, additional_replay=2*steps if host=='pigdm' and
                arms==PRESETS['pigdm-k1'][1] else 0, replay_diagnostic_total=4*steps,
                formal_scalar=2*len(IDS)*steps, extra_scalar_anchor=0,
                historical_quality_arms=0)


def archive_cells(preset):
    evidence = io.read(EVIDENCE)
    io.require(evidence['archive_commit']==ARCHIVE and
               (evidence['a160']['status'],evidence['a160']['complete_pairs'],evidence['a160']['planned_pairs']) ==
               ('partial',28,120), 'P1 parent archive identity differs')
    io.require(set(evidence['a160']['cells'])=={f'pigdm_{task}' for task in TASKS}, 'Missing A160 cells')
    for status in evidence['a160']['cells'].values():
        io.require(status['status']=='pending' and status['pairs']==0, 'Unexpected A160 K1 reuse evidence')
    host, arms = PRESETS[preset]
    cells = []
    for task in TASKS:
        entry = evidence['cells'][f'{host}_{task}']
        cfg = entry['protocol']
        grid, active, _ = a154.panel.schedule(host)
        parent = 'A154' if host=='pigdm' else 'A152'
        old = ('SCALAR','K8','K12') if host=='pigdm' and task==TASKS[0] else (
              ('SCALAR','K2','K12') if host=='pigdm' else ('SCALAR','K4','K8','K12'))
        io.require((cfg['experiment'],cfg['host'],cfg['task'])==(parent,host,task) and cfg['grid']==grid
                   and cfg['positions']==list(active) and tuple(cfg['arms'])==old,
                   f'Archived native grid/physical window differs: {host}/{task}')
        io.require(cfg['checkpoint']['sha256']==io.CHECKPOINTS['ffhq']['sha256'],
                   'Unexpected FFHQ denoiser identity')
        for path, expected in entry['code_sha256'].items():
            path = Path(path)
            if path.name=='diag_a154_depth_holdout_sr_audit.py':
                io.require(expected==A154_ENTRY_SHA, 'A154 deblur execution entry fingerprint differs')
            else:
                base = PROJECTS/('experiment_cards' if path.suffix=='.md' else 'utils')
                asset(base/path.name, expected)
        if host=='dps':
            io.require(cfg['solver_rtol']==a154.panel.temporal.late.depth.GRAD_RTOL==.01 and
                       cfg['caps']=={'K4':4,'K8':8,'K12':12}, 'Archived A152 solve differs')
        io.require(tuple(case['image_id'] for case in entry['cases'])==IDS and
                   len({case['image_sha256'] for case in entry['cases']})==10, 'Wrong FFHQ holdout cohort')
        for case in entry['cases']:
            n = int(case['image_id'])
            io.require((case['task'],case['seed'],case['sigma'],case['measurement_seed'],case['kernel_seed'],
                        case['mask_seed'],case['key']) == (task,1000+n,.05,(2000 if host=='pigdm' else 1000)+n,
                        3000+n,2001000+n,f'{task}_{n:05d}_n050_s{1000+n}'),
                       'Archived deblur case identity or seeds differ')
        if task==TASKS[0]:
            io.require(cfg['kernel'] is None, 'Gaussian operator should use its built-in kernel')
        else:
            io.require(cfg['kernel'] and Path(cfg['kernel']).name=='motion_kernel.npy' and
                       len(cfg['source_sha256'][cfg['kernel']])==64, 'Missing archived motion kernel identity')
        cells.append(dict(**entry, arms=list(arms)))
    io.require([case['image_sha256'] for case in cells[0]['cases']]==
               [case['image_sha256'] for case in cells[1]['cases']], 'FFHQ panels differ across the paired tasks')
    return evidence['a160'], cells


def observation(path, expected):
    import torch
    asset(path, expected)
    data = torch.load(path, map_location='cpu', weights_only=True)
    io.require(set(data)=={'y','mask'} and data['mask'] is None and data['y'].dtype==torch.float32 and
               tuple(data['y'].shape)==(1,3,256,256) and torch.isfinite(data['y']).all(),
               f'Invalid archived deblur tensor: {path}')
    return data['y']


def truth(host, path):
    from modules.main_single import load_image_as_tensor
    return a154.shared.load_image(path) if host=='pigdm' else load_image_as_tensor(path)


def kernel_array(kernel_id):
    import numpy as np
    if kernel_id is None:
        return None
    asset(kernel_id['path'], kernel_id['sha256'])
    kernel = np.load(kernel_id['path'], allow_pickle=False)
    io.require(kernel.shape==(61,61) and kernel.dtype==np.float32 and np.isfinite(kernel).all()
               and (kernel>=0).all() and kernel.sum()>0, 'Frozen motion kernel is malformed')
    return kernel


def adjoint_and_observation(cell, case, kernel, device, observed):
    """Check the native linear H/Ht; on the target also replay the frozen noise construction."""
    import torch
    with torch.no_grad():
        source = truth(cell['host'], case['image']).to(device)
        generator = torch.Generator(device=device).manual_seed(161000)
        op = a154.parent.operator(cell['host'], case, device, kernel)
        view = a154.panel.parent.ObservedResponse(op)
        x = torch.randn(source.shape, dtype=torch.float32, device=device, generator=generator)
        hx = view.H(x)
        y = torch.randn(hx.shape, dtype=torch.float32, device=device, generator=generator)
        adjoint = view.Ht(y)
        left = float((hx.double()*y.double()).sum())
        right = float((x.double()*adjoint.double()).sum())
        adjoint_error = abs(left-right)/max(float(hx.double().norm()*y.double().norm()),1e-30)
        clean = view.H(source)
        observed = observed.to(device)
        rms = float((observed.double()-clean.double()).square().mean().sqrt())
        io.require(math.isfinite(adjoint_error) and adjoint_error<=2e-5 and
                   math.isfinite(rms) and abs(rms/.05-1)<=.02, 'Adjoint or archived noise gate failed')
        target_error = None
        h_actions = 2
        if device.startswith('cuda'):
            noise = torch.Generator(device=device).manual_seed(case['measurement_seed'])
            recreated = clean+case['sigma']*torch.randn(clean.shape,device=device,dtype=torch.float32,generator=noise)
            target_error = float((recreated.double()-observed.double()).abs().max())
            io.require(target_error<=5e-6, f'Target regenerated observation differs: {target_error:g}')
    return dict(adjoint_error=adjoint_error, archived_noise_rms=rms, target_noise_max_abs=target_error,
                H=h_actions, Ht=1, physical_vjp=0, score_forwards=0)


def verify_model_library():
    source = io.read(GUIDED_PLAN)['model_library_sources']
    return {name:asset(importlib.import_module(name).__file__, record['sha256'])
            for name,record in source.items()}


def metric_gate(sample):
    import torch
    import lpips
    from torchvision.models import AlexNet_Weights
    name = AlexNet_Weights.IMAGENET1K_V1.url.rsplit('/',1)[-1]
    backbone = asset(Path(torch.hub.get_dir())/'checkpoints'/name)
    io.require(backbone['sha256'].startswith('7be5be79'), 'Cached AlexNet SHA-256 prefix differs')
    calibration = asset(Path(lpips.__file__).parent/'weights/v0.1/alex.pth')
    report = a154.bridge.output_metrics((sample*.85+.03).clamp(-1,1), sample)
    io.require(0<report['quality']['psnr']<100 and report['raw_mse']>0, 'CPU metric gate failed')
    return dict(backbone=backbone, calibration=calibration, values=report)


def adapter_gate(host, cfg):
    import torch
    references = {}
    if host=='pigdm':
        from utils.native_ray_transfer import verify
        verify('A84')
        rt = a154.history.native({'case':{'task':cfg['task']}}, host)
        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
            diffusion = rt.original_diffusion()
        io.require(rt.policy.__name__=='utils.noise_signal_shrink' and rt.rules.STEPS==100 and rt.rules.ETA==1.
                   and diffusion.alphas.shape==(1001,) and diffusion.alphas[0]==1 and
                   bool((diffusion.alphas.diff()<0).all()), 'PiGDM adapter/coefficients differ')
        references['alphas'] = tensor_id(diffusion.alphas)
    else:
        rt = a154.history.native({'case':{'task':cfg['task']}}, host)
        with a154.native.dps_reference_scope():
            sampler, condition, _ = rt.reference(str(PROJECTS.parent/'DPS'))
        native = sampler.create_sampler(**cfg['diffusion_config'])
        io.require(native.timestep_map[::-1]==cfg['grid'] and native.num_timesteps==1000 and
                   all(Path(module.__file__).resolve().is_relative_to(PROJECTS.parent/'DPS')
                       for module in (sampler,condition)), 'DPS vendored grid/source differs')
    a154.panel.native_instrument(rt, host, tuple(cfg['positions']), (), None, None)
    return dict(adapter=asset(rt.__file__), **references)
