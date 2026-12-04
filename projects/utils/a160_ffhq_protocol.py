"""Freeze the existing FFHQ cohort and qualify all selected native host inputs."""
from functools import cache
import hashlib
import importlib
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from utils import a156_frozen_scalar_evidence as evidence
from utils import a160_native_runtime as rt

PROJECTS = evidence.PROJECTS
REPO = PROJECTS.parent
PARENT = 'be7018e24b2d84c067506b91f7159c82f2bda109'
COMPATIBLE_PRIOR_CODE = (
    dict(
        commit='56392d1fbc45384917d6e43d66eb5aabd0011d5b',
        tree='234fe02d7007809a7f1f2a5828c37e77a74959c3',
        native_parent=PARENT,
    ),
)
IMAGES = Path('/home/lzy/FFHQ/00000/00000')
A102 = Path(rt.parent.zaps.rules.ROOT)
A154 = rt.a154.ROOT
ROOT = A154.with_name('diag_a160_multimodel_multitask_main')
IDS = evidence.IDS
REPRESENTATIVES = ('00020', '00024')
SIGMA = .05
SIZE = 256
CELL_NAMES = tuple(f'{host}_{task}' for host in rt.HOSTS for task in rt.TASKS)


def identity(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_code():
    commit = evidence.git('rev-parse', 'HEAD')
    rt.files.require(evidence.git('merge-base', commit, PARENT) == PARENT and commit != PARENT and
                     not evidence.git('status', '--porcelain', '--untracked-files=no'),
                     'A160 requires a clean committed checkout on the fixed A158 parent')
    return dict(commit=commit, tree=evidence.git('rev-parse', 'HEAD^{tree}'), native_parent=PARENT)


def historical_prepare():
    fn = rt.parent.prepare
    files = SimpleNamespace(read=cache(rt.files.read), digest=cache(rt.files.digest), require=rt.files.require)
    history = SimpleNamespace(load_sources=cache(rt.history.load_sources))
    return FunctionType(fn.__code__, dict(fn.__globals__, IDS=IDS, files=files, history=history), fn.__name__)


def dps_config():
    import yaml
    from utils import dps_missing_tasks, dps_multiplier_transfer

    directory = REPO / 'DPS' / 'configs'
    sampler = yaml.safe_load((directory / 'diffusion_config.yaml').read_text())
    native_tasks = {task: yaml.load((directory / f'{task}_config.yaml').read_text(), Loader=yaml.FullLoader)
                    for task in rt.TASKS}
    dps_missing_tasks.validate(sampler, native_tasks)
    dps_multiplier_transfer.validate(sampler, native_tasks)
    adapter = rt.native_adapter('dps', 'motion_deblur')
    module, condition, _ = adapter.reference(str(REPO / 'DPS'))
    sampler_impl = module.create_sampler(**sampler)
    rt.files.require(sampler_impl.num_timesteps == 1000 and
                     sampler_impl.timestep_map[::-1] == list(range(999, -1, -1)),
                     'A160 vendored DPS sampler grid differs')
    rt.files.require(all(Path(src.__file__).resolve().is_relative_to(REPO / 'DPS')
                         for src in (module, condition)), 'A160 DPS imported outside the worktree')
    return sampler, {task: row['conditioning']['params']['scale'] for task, row in native_tasks.items()}


def qualify_cell(host, task, archive, dps):
    import numpy as np
    from utils import pigdm_noisy_r1

    files = rt.files
    grid, active, _ = rt.panel.schedule(host)
    files.require(archive['host'] == host and archive['task'] == task and archive['grid'] == grid,
                  'A149 native grid or cell changed')
    cfg = dict(host=host, task=task, size=SIZE, grid=grid, positions=archive['positions'],
               source_sha256=archive['source_sha256'], cases=archive['cases'],
               budget=dict(zip(('F', 'VJP', 'optimizer_backward'), rt.BUDGETS[host])))
    kernel = None
    if task == 'motion_deblur':
        path = Path(archive['kernel'])
        manifest = dict(path=str(path), sha256=archive['source_sha256'][str(path)])
        kernel = np.load(path, allow_pickle=False)
        files.require(kernel.shape == (61, 61) and kernel.dtype == np.float32 and
                      np.isfinite(kernel).all() and float(kernel.sum()) > 0 and not (kernel < 0).any() and
                      files.digest(path) == manifest['sha256'], f'A160 motion kernel differs: {path}')
        cfg['kernel'] = manifest
    else:
        files.require(archive['kernel'] is None, 'Unexpected frozen kernel for non-motion task')
    if host == 'zaps':
        cfg['sampler'] = rt.parent.zaps.rules.configuration(task)
        files.require(cfg['positions'] == grid, 'A160 ZAPS final epoch coverage differs')
        cfg['adapter'] = 'modules.zaps_algorithm.ZAPS.optimize'
        rt.zaps_ours_loop(None)  # Compile and assert the single insertion point without calling it.
    else:
        adapter = rt.native_adapter(host, task)
        files.require(Path(adapter.__file__).resolve().is_relative_to(PROJECTS / 'utils') and
                      tuple(cfg['positions']) == active and len(active) == len(grid) // 10,
                      'A160 native adapter source or late window differs')
        cfg['adapter'] = adapter.__name__ + '.run'
        files.require(adapter.policy is rt.shrink, 'A160 native noise-aware selector differs')
        rt.panel.native_instrument(adapter, host, active, (), None, None)
        if host == 'dps':
            sampler, scales = dps
            files.require(sampler == archive['diffusion_config'], 'DPS YAML differs from the A149/A75/A88 plan')
            cfg.update(sampler=sampler, dps_root='DPS', ps_scale=scales[task],
                       archived_dps_root=archive['dps_root'])
        else:
            files.require(pigdm_noisy_r1.STEPS == len(grid) and adapter.rules is pigdm_noisy_r1,
                          'A160 PiGDM is not using A85R1 published coefficients')
            cfg['sampler'] = dict(steps=pigdm_noisy_r1.STEPS, eta=pigdm_noisy_r1.ETA,
                                  coefficients='A85R1', sigma=SIGMA)
    return cfg, kernel


def cpu_operator_gate(cfg, kernel):
    import torch

    host, task = cfg['host'], cfg['task']
    case = cfg['cases'][0]
    truth = rt.load_truth(host, case['image'])
    rt.files.require(truth.shape == (1, 3, SIZE, SIZE) and truth.dtype == torch.float32,
                     'A160 native image loader differs')
    op = rt.parent.operator(host, case, 'cpu', kernel)
    shape = (1, 3, SIZE, SIZE)
    if task == 'super_resolution':
        shape = (1, 3, SIZE // 4, SIZE // 4)
    elif task == 'inpainting' and host == 'pigdm':
        shape = (1, 3, op.indices.numel())
    with torch.no_grad():
        observation = op.H(truth)
    rt.files.require(observation.shape == shape and bool(torch.isfinite(observation).all()) and
                     (rt.mask_of(op) is not None) == (task == 'inpainting'),
                     f'A160 {host}/{task} observation layout or mask differs')
    return rt.adjoint_gate(op, truth)


def cpu_pigdm_schedule():
    import torch

    # The vendored constructor hardcodes two .cuda() transfers of schedule tensors.
    # Redirect only those transfers for this CPU probe. Production uses the original constructor.
    adapter = rt.native_adapter('pigdm', rt.TASKS[0])
    with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
        schedule = adapter.original_diffusion()
    rt.files.require(schedule.num_diffusion_timesteps == 1000 and schedule.alphas.shape == (1001,) and
                     schedule.alphas[0] == 1 and bool((schedule.alphas.diff() < 0).all()),
                     'A160 PiGDM vendored diffusion schedule differs')
    return schedule


def qualify(hosts, images, a102, a154):
    import torch
    from PIL import Image
    from modules.diffusion_model import FFHQDiffusionModel
    from modules.zaps_algorithm import ZAPS
    from utils import native_ray_transfer

    code = check_code()
    files = rt.files
    files.require(all(Path(importlib.import_module(cls.__module__).__file__).resolve()
                      .is_relative_to(PROJECTS / 'modules') for cls in (FFHQDiffusionModel, ZAPS)),
                  'A160 model or ZAPS core imported outside the worktree')
    reference = {}
    prior_cell = a154 / 'holdout_zaps_gaussian_deblur'
    frozen = evidence.frozen_config(prior_cell, 'gaussian_deblur', reference)
    prior, reference['summary'] = evidence.read_source(prior_cell / 'summary.json')
    files.require((prior['experiment'], prior['mode'], prior['host'], prior['task'], prior['status']) ==
                  ('A154', 'holdout', 'zaps', 'gaussian_deblur', 'complete') and
                  [row['case'] for row in prior['cases']] == frozen['cases'] and
                  all(row['status'] == 'complete' for row in prior['cases']),
                  'A160 requires the completed A154 cohort with matching frozen rows')
    checkpoint = frozen['checkpoint']
    files.require(checkpoint['sha256'] == files.CHECKPOINTS['ffhq']['sha256'],
                  'A160 does not have the frozen FFHQ checkpoint ID')
    image_hashes = {case['image_id']: case['image_sha256'] for case in frozen['cases']}
    for image_id, sha in image_hashes.items():
        path = images / f'{image_id}.png'
        files.require(files.digest(path) == sha, f'A160 frozen FFHQ image changed: {path}')
        with Image.open(path) as image:
            files.require(image.format == 'PNG' and image.size == (SIZE, SIZE), f'Unexpected PNG layout: {path}')
            image.verify()

    # A149 validates the plan's checkpoint bytes and native historical inputs.
    prepare = historical_prepare()
    dps = dps_config() if 'dps' in hosts else None
    if 'pigdm' in hosts:
        native_ray_transfer.verify('A84')
        cpu_pigdm_schedule()
    configs, gates = {}, {}
    for host in hosts:
        for task in rt.TASKS:
            name = f'{host}_{task}'
            archive = prepare(host, task, images, a102)
            files.require(archive['checkpoint'] == checkpoint and
                          tuple(row['image_id'] for row in archive['cases']) == IDS and
                          {row['image_id']: row['image_sha256'] for row in archive['cases']} == image_hashes,
                          f'A160 {name} inputs differ from the A154 cohort')
            cfg, kernel = qualify_cell(host, task, archive, dps)
            configs[name] = cfg, kernel
            gates[name] = cpu_operator_gate(cfg, kernel)
            print(f'A160 CPU {name} adjoint={gates[name]:.3g} adapter={cfg["adapter"]}', flush=True)
    software, sources = evidence.software_environment(torch)
    files.require(torch.get_default_dtype() == torch.float32 and
                  Path(sources['metrics_code']).is_relative_to(PROJECTS / 'utils'),
                  'A160 default dtype or metrics code origin differs')
    return dict(experiment='A160', schema=2, code=code, checkpoint=checkpoint,
                model_config=FFHQDiffusionModel.MODEL_CONFIG, reference=reference, images=image_hashes,
                sigma=SIGMA, size=SIZE, software=software, precision='LEGACY_IEEE',
                arms=list(rt.ARMS), method='original_noise_shrink_native_scalar_A118_physical_K1',
                representatives=list(REPRESENTATIVES)), configs, dict(adjoint=gates, software_sources=sources)
