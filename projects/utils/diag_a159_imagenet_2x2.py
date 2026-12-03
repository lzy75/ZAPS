"""Run or preflight the A159 ImageNet ten-image paired blur comparison."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from utils import a159_imagenet_evidence as frozen
from utils import diag_a156_frozen_strong_scalar_2x2 as a156
from utils.a54_session import exclusive

ev, rt, files = a156.ev, a156.rt, a156.files
TASKS = ev.TASKS
CARD = ev.PROJECTS / 'experiment_cards' / 'A159_imagenet_2x2_v1.md'
COHORT = 'ImageNet 256×256, 00000–00009, previously evaluated in A114'
OBSERVATION_SOURCE = 'generated_A159_clean_plus_scaled_normal'
EFFECTS = (*a156.COMPARISONS, 'K1_one_minus_original')
CASE_COST = dict(forwards=390, optimizer_backward_completed=13)
CASE_COUNT = len(TASKS) * len(frozen.IMAGE_HASHES)
RATIOS = {
    'original_K1/SCALAR': ('original_K1', 'original_SCALAR'),
    'one_K1/SCALAR': ('one_K1', 'one_SCALAR'),
    'one/original_SCALAR': ('one_SCALAR', 'original_SCALAR'),
    'one/original_K1': ('one_K1', 'original_K1'),
}


def qualify(data, checkpoint, motion, config, manifest):
    import numpy as np
    from modules.diffusion_model import ImageNetDiffusionModel

    commit = ev.git('rev-parse', 'HEAD')
    files.require(subprocess.run(('git', '-C', str(ev.PROJECTS.parent), 'merge-base', '--is-ancestor',
                                  frozen.A156, commit), check=False).returncode == 0 and
                  not ev.git('status', '--porcelain', '--untracked-files=no'),
                  'A159 requires a clean tracked checkout descended from the frozen A156 commit')
    config.update(commit=commit, checkpoint_path=str(checkpoint), data_path=str(data), motion_path=str(motion))
    manifest['code'] = dict(commit=commit, tree=ev.git('rev-parse', 'HEAD^{tree}'),
                            sources={Path(path).name: ev.ref(Path(path)) for path in
                                     (__file__, frozen.__file__, a156.__file__, rt.__file__, ev.__file__)})
    manifest['cohort_source'] = frozen.PANEL_SOURCE
    manifest['card'] = ev.ref(CARD)
    manifest['imagenet_reference'] = frozen.checked_ref(frozen.MANIFEST, frozen.MANIFEST_SHA)
    reference = files.read(frozen.MANIFEST)['archived_reference']
    sha = frozen.protocol.CHECKPOINTS['imagenet']['sha256']
    grid = rt.panel.schedule('zaps')[0]
    files.require(sha == reference['checkpoint_sha256_verified_in_prior_upload'] and
                  grid[::-1] == reference['actual_timesteps_ascending'],
                  'ImageNet reference checkpoint or actual time grid differs')
    manifest['images'] = frozen.frozen_images(data)
    manifest['checkpoint'] = frozen.checked_ref(checkpoint, sha)
    manifest['motion_kernel'] = frozen.checked_ref(motion, frozen.MOTION_SHA)
    kernel = np.load(motion, allow_pickle=False)
    files.require(kernel.shape == (61, 61) and kernel.dtype == np.float32 and np.isfinite(kernel).all(),
                  'Unexpected frozen A102 motion-kernel layout')
    config.update(dataset='imagenet', sigma=frozen.SIGMA, cohort_source=frozen.PANEL_SOURCE,
                  checkpoint=manifest['checkpoint'], model_config=ImageNetDiffusionModel.MODEL_CONFIG,
                  diffusion=dict(steps=1000, beta_start=1e-4, beta_end=.02, schedule='linear'),
                  grid=grid, grid_order='descending execution order', arm_order='rotate by task index plus image index',
                  observation='y = H(x) + 0.05 e, float32 CPU e from a private generator seeded with 1000 + image ID',
                  sampler_seed='1000 + image ID',
                  preprocessing='modules.main_single.load_image_as_tensor: RGB, LANCZOS 256x256, [-1,1]',
                  clocks=dict(method='shared CUDA-synchronized prefix plus individual CUDA-synchronized suffix',
                              comparisons='median within-image ratios in the same task',
                              occupancy='both arms have samples and no other PID in prefix or either suffix'))
    for task in TASKS:
        is_motion = task == 'motion_deblur'
        sampler = rt.runtime.rules.configuration(task)
        config['tasks'][task] = dict(
            grid=grid, cases=frozen.cases(manifest['images'], task), sampler=sampler,
            kernel=manifest['motion_kernel'] if is_motion else dict(size=61, sigma=3.),
            boundary='zero padding 30, exact physical adjoint',
        )
    return {task: kernel if task == 'motion_deblur' else None for task in TASKS}


def qualify_software(config, manifest):
    import torch
    from modules.main_single import load_image_as_tensor

    software, sources = ev.software_environment(torch)
    config['software'] = software
    manifest['software_sources'] = sources
    manifest['preprocessing'] = ev.ref(Path(load_image_as_tensor.__code__.co_filename))


def adjoint_probe(case, device, kernel, counts):
    import torch

    op = rt.make_operator(case, device, kernel, counts)
    generator = torch.Generator(device='cpu').manual_seed(156000)
    x = torch.randn((1, 3, 256, 256), generator=generator).to(device)
    hx = op.H(x)
    u = hx + .125 * torch.randn(x.shape, generator=generator).to(device)
    lhs, rhs = float((hx.double() * u).sum()), float((op.transpose(u).double() * x).sum())
    finite = math.isfinite(lhs) and math.isfinite(rhs)
    return dict(passed=finite and abs(lhs - rhs) <= 2e-5 * max(1., abs(lhs), abs(rhs)),
                lhs=lhs if finite else None, rhs=rhs if finite else None, kernel=rt.tensor_id(op.kernel))


def pair_row(case, state):
    evidence = state['observation_evidence']
    row = dict(dataset=case['dataset'], image_sha256=case['image_sha256'], sigma=case['sigma'],
               measurement_seed=case['measurement_seed'], sampling_seed=case['seed'],
               observation_sha256=evidence['observation_tensor']['sha256'],
               standard_noise_sha256=evidence['standard_noise_tensor']['sha256'],
               measured_noise_rms=evidence['measured_noise_rms'],
               **a156.pair_row(case['task'], case['image_id'], state))
    for metric in ev.METRICS:
        row[f'K1_one_minus_original_{metric}'] = row[f'one_K1_{metric}'] - row[f'original_K1_{metric}']
    for arm in rt.ARMS:
        row[f'{arm}_physical_residual_mse'] = state['suffix_audits'][arm]['physical_residual_mse']
        files.require(math.isfinite(row[f'{arm}_full_seconds']) and row[f'{arm}_full_seconds'] > 0,
                      f'Invalid method time for {arm}')
    for name, (candidate, reference) in RATIOS.items():
        row[f'clock_{name}'] = row[f'{candidate}_full_seconds'] / row[f'{reference}_full_seconds']
    return row


def summarize(rows, full_task):
    effects = EFFECTS if full_task else tuple(effect for effect in EFFECTS if effect != 'interaction')
    stats = a156.group(rows, effects)
    stats['interaction_identifiable'] = full_task
    for arm, value in stats['arms'].items():
        value['physical_residual_mse_mean'] = statistics.mean(row[f'{arm}_physical_residual_mse'] for row in rows)
    stats['clock'] = {}
    for name, arms in RATIOS.items():
        column = f'clock_{name}'
        unshared = [row[column] for row in rows
                    if all(row[f'{arm}_timing_status'] == 'no_other_pid_sampled' for arm in arms)]
        stats['clock'][name] = dict(pairs=len(rows),
                                   median=statistics.median(row[column] for row in rows) if rows else None,
                                   both_no_other_pid_sampled=len(unshared),
                                   unshared_median=statistics.median(unshared) if unshared else None)
    return stats


def interpretation(groups):
    decision = a156.interpretation(groups)
    decision['psnr_support_with_nonworsening_ssim_lpips'] = decision.pop('three_metrics_same_direction')
    return decision


class Run(a156.Run):
    experiment = 'A159'

    def __init__(self, root, gpu):
        super().__init__(root, None, gpu)
        self.status.update(experiment='A159', stage='preflight_files', physical_gpu=gpu)
        self.gate['tasks'] = {task: dict(cases={}, formal=dict.fromkeys(frozen.IMAGE_HASHES, 'pending'))
                              for task in TASKS}
        self.config.pop('replay_limits')
        self.config.update(experiment='A159', cohort=COHORT, baseline=frozen.A156, noise_reference=frozen.A157,
                           case_cost=CASE_COST, batch_cost={key: value * CASE_COUNT for key, value in CASE_COST.items()},
                           physical_gpu=gpu)
        self.manifest.pop('parent_root')
        self.manifest.update(parent_baseline=frozen.A156, observation_reference=frozen.A157)
        del self.ledger['replay']

    def prepare_inputs(self, kernels, device):
        import torch
        from modules.main_single import load_image_as_tensor

        diagnostic = self.ledger['preflight']['observation_and_geometry']
        counts = diagnostic['counts']
        started = time.perf_counter()
        try:
            truths = {}
            for image_id, image in self.manifest['images'].items():
                path = Path(image['path'])
                frozen.checked_ref(path, image['sha256'])
                truth = load_image_as_tensor(str(path))
                files.require(truth.dtype == torch.float32 and list(truth.shape) == [1, 3, 256, 256] and
                              bool(torch.isfinite(truth).all()) and float(truth.min()) >= -1. and
                              float(truth.max()) <= 1., f'{image_id}: ImageNet preprocessing differs')
                truths[image_id] = truth
                image['preprocessed_tensor'] = rt.tensor_id(truth)
            prepared, noise_ids = {}, {}
            with torch.no_grad():
                for task in TASKS:
                    cfg, gate = self.config['tasks'][task], self.gate['tasks'][task]
                    kernel = kernels[task]
                    gate['geometry'] = adjoint_probe(cfg['cases'][0], device, kernel, counts)
                    files.require(gate['geometry']['passed'], f'{task}: physical adjoint gate failed')
                    for case in cfg['cases']:
                        image_id = case['image_id']
                        row = gate['cases'][image_id] = dict(status='checking', observation_source=OBSERVATION_SOURCE)
                        try:
                            truth = truths[image_id]
                            op = rt.make_operator(case, device, kernel, counts)
                            clean = op.H(truth.to(device)).cpu()
                            y, normal, evidence = frozen.observation(clean, case['measurement_seed'])
                            normal_id = evidence['standard_noise_tensor']
                            files.require(noise_ids.setdefault(image_id, normal_id) == normal_id,
                                          f'{image_id}: cross-task standard noise differs')
                            path = self.root / 'inputs' / task / image_id / 'measurement_basis.pt'
                            path.parent.mkdir(parents=True)
                            torch.save(dict(clean=clean, standard_noise=normal), path)
                            evidence['measurement_basis'] = ev.ref(path)
                            row.update(status='passed', evidence=evidence)
                            prepared[case['key']] = (truth, y)
                        except BaseException as error:
                            row.update(status='failed', error=repr(error))
                            raise
            return prepared
        finally:
            diagnostic['wall_seconds'] = time.perf_counter() - started
            self.persist()

    def formal(self, model, kernels, prepared):
        self.status['stage'] = 'formal'
        for task_index, task in enumerate(TASKS):
            cfg, gate = self.config['tasks'][task], self.gate['tasks'][task]
            for index, case in enumerate(cfg['cases']):
                image_id = case['image_id']
                check = gate['formal'][image_id] = dict(status='running')
                offset = (task_index + index) % len(rt.ARMS)
                arms = rt.ARMS[offset:] + rt.ARMS[:offset]
                try:
                    print(f'A159 CASE {task} {image_id} arms={arms}', flush=True)
                    truth, y = prepared[case['key']]
                    evidence = gate['cases'][image_id]['evidence']
                    state = self.run_case('formal', cfg, case, truth, y, kernels[task], model, arms,
                                          observation_evidence=evidence, audit_trace=frozen.audit_steps)
                    files.require(state['actual_model_cost'] == CASE_COST and
                                  all(state['suffix_audits'][arm]['status'] == 'passed' and
                                      state['suffix_audits'][arm]['steps_checked'] == 30 for arm in rt.ARMS),
                                  'A159 shared case budget or 30-step audit differs')
                    self.rows.append(pair_row(case, state))
                    check.update(status='passed', run=self.manifest['case_runs'][f'formal/{task}/{image_id}'])
                except BaseException as error:
                    check.update(status='failed', error=repr(error))
                    raise
                finally:
                    self.persist()
        expected = [(task, image_id) for task in TASKS for image_id in frozen.IMAGE_HASHES]
        files.require([(row['task'], row['image_id']) for row in self.rows] == expected,
                      'A159 paired coverage differs')
        count = self.status['cost_by_stage']['formal']['counts']
        files.require(count['forward_attempts'] == count['forwards'] == CASE_COUNT * CASE_COST['forwards'] and
                      count['optimizer_backward_attempts'] == count['optimizer_backward_completed'] ==
                      CASE_COUNT * CASE_COST['optimizer_backward_completed'] and
                      count['input_vjp_attempts'] == count['input_jvp_attempts'] == 0,
                      'A159 batch budget differs')

    def execute(self, data, checkpoint, motion):
        import torch
        from modules.diffusion_model import ImageNetDiffusionModel
        from torch._dynamo import trace_rules
        from utils.a67_model_freeze import frozen_network
        from utils.historical_ffhq_runtime import precision

        kernels = qualify(data, checkpoint, motion, self.config, self.manifest)
        (self.root / 'experiment_card.md').write_bytes(CARD.read_bytes())
        self.status['stage'] = 'preflight_environment'
        self.persist()
        qualify_software(self.config, self.manifest)
        self.status['stage'] = 'preflight_resources'
        self.persist()
        files.require(os.environ.get('CUDA_VISIBLE_DEVICES') == str(self.gpu),
                      'Set CUDA_VISIBLE_DEVICES to the single physical GPU selected by --gpu/A159_GPU')
        admission = rt.panel.admission
        try:
            self.config['resources'] = admission.check(
                torch, self.root, minimum_gpu_free=frozen.protocol.MIN_FREE['imagenet'], experiment=self.experiment)
        except admission.ResourceShortage as error:
            self.config['resources'] = error.report
            raise
        # Dynamo builds a rule map from live Torch objects before A156 patches derivative APIs.
        trace_rules.get_torch_obj_rule_map()
        with precision('LEGACY_IEEE') as policy:
            device = ev.device_environment(torch, self.gpu, policy)
            files.require(device['default_dtype'] == 'torch.float32', 'A159 requires A156 float32')
            self.config['environment'] = dict(device=device)
            self.status['stage'] = 'preflight_observations'
            prepared = self.prepare_inputs(kernels, 'cuda:0')
            self.status['stage'] = 'load_model'
            self.set_branch('same_batch_four_arms')
            model = ImageNetDiffusionModel(str(checkpoint), device='cuda:0')
            files.require(all(param.dtype == torch.float32 for param in model.model.parameters()),
                          'ImageNet checkpoint did not load as float32')
            with frozen_network(model.model):
                self.formal(model, kernels, prepared)
        self.status.update(status='complete', stage='complete')

    def finish(self):
        self.persist()
        groups = {}
        for task in TASKS:
            rows = [row for row in self.rows if row['task'] == task]
            gate = self.gate['tasks'][task]
            complete = all(isinstance(row, dict) and row['status'] == 'passed' for row in gate['formal'].values())
            stats = groups[task] = summarize(rows, complete and len(rows) == len(frozen.IMAGE_HASHES))
            phases = [phase for key, phase in self.ledger['formal'].items() if key.startswith(f'{task}/')]
            stats['actual_formal_cost'] = {
                key: sum(phase.get('counts', {}).get(key, 0) for phase in phases) for key in rt.COST
            }
        decision = dict(outcome='gate_failed')
        if self.status['status'] == 'complete' and all(g['interaction_identifiable'] for g in groups.values()):
            decision = interpretation(groups)
        report = dict(**self.status, groups=groups, interpretation=decision, method_equivalent=a156.METHOD,
                      cohort=COHORT)
        files.write(self.root / 'summary.json', report)
        with (self.root / 'paired_per_image.csv').open('w', newline='') as handle:
            columns = list(self.rows[0]) if self.rows else ['task', 'image_id', 'observation_source']
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        summary = [
            f'A159 {self.status["status"]} | {self.status["branch"]} | {decision["outcome"]}',
            COHORT,
            f'commit={self.config.get("commit", "unavailable")} A156={frozen.A156} A157={frozen.A157}',
            f'root={self.root} run.log={self.root / "run.log"}',
            'Each arm: method NFE=300 (270 shared + 30 suffix), 10 optimizer backwards, 0 input VJP/JVP.',
            'Physical batch budget: 7800 model forwards (NFE), 260 optimizer backwards, 0 input VJP/JVP.',
            f'Actual counts={self.status["actual_cost"]}. Lower bound={self.status["cost_is_lower_bound"]}. '
            f'Elapsed={self.status["actual_wall_seconds"]:.1f}s.',
            'Mean paired quality deltas are candidate minus reference. Strict wins use higher PSNR/SSIM and '
            'lower LPIPS. For interaction the same sign convention describes the change in the K1 effect.',
            'D_original and D_one compare K1 with SCALAR at the indicated target. '
            'The one_minus_original rows compare targets within each controller.',
            'Method time counts the shared prefix once per arm plus its synchronized suffix and sampler '
            'instrumentation. It excludes scoring and artifact writes. Batch counts the prefix once per case.',
            'Clock ratios are medians of within-image quotients. The occupancy-filtered numerator and '
            'denominator both require samples with no other PID during prefix and suffix.',
        ]
        if 'error' in self.status:
            summary.append(f'Failure ({self.status["stage"]}): {self.status["error"]}')
        for task, stats in groups.items():
            images = stats['images']
            gate = self.gate['tasks'][task]
            summary.append(f'{task} σ={frozen.SIGMA}: {images}/10 paired, '
                           f'adjoint={gate.get("geometry", {}).get("passed")}, '
                           f'interaction_identifiable={stats["interaction_identifiable"]}')
            cost = stats['actual_formal_cost']
            summary.append(f'  Actual sampling: {cost["forwards"]}F/NFE, '
                           f'{cost["optimizer_backward_completed"]}B, '
                           f'{cost["input_vjp_attempts"]} input VJP, {cost["input_jvp_attempts"]} input JVP.')
            for effect, metrics in stats['effects'].items():
                parts = []
                for name in ('psnr', 'ssim', 'lpips'):
                    metric = metrics[name]
                    parts.append(f'{name.upper()} {metric["mean"]:+.6f} '
                                 f'wins={metric["strict_wins"]}/{images} ({metric["strict_win_rate"]:.0%}) '
                                 f'ties={metric["ties"]} worst={metric["worst_id"]} ({metric["worst"]:+.6f})')
                summary.append(f'  {effect}: ' + ' | '.join(parts))
            for arm, item in stats['arms'].items():
                summary.append(f'  {arm}: mean {item["method_seconds_mean"]:.3f}s, '
                               f'K1 accepts mean={item["physical_updates_mean"]:.2f}, '
                               f'physical MSE mean={item["physical_residual_mse_mean"]:.6g}, '
                               f'occupancy={item["timing_status"]}')
            for name, item in stats['clock'].items():
                if item['pairs']:
                    summary.append(f'  Time {name}: median={item["median"]:.4f}x, '
                                   f'no-other-PID pairs={item["both_no_other_pid_sampled"]}/{item["pairs"]}, '
                                   f'median on those pairs={item["unshared_median"]}')
        if decision.get('psnr_support_with_nonworsening_ssim_lpips'):
            summary.append('Both tasks pass the PSNR criterion. Mean SSIM and mean LPIPS do not worsen on either task.')
        (self.root / 'SUMMARY.txt').write_text('\n'.join(summary) + '\n')
        self.manifest['run_log'] = str(self.root / 'run.log')
        self.manifest['outputs'] = {name: ev.ref(self.root / name) for name in
                                    ('status.json', 'gate.json', 'resolved_config.json', 'summary.json',
                                     'paired_per_image.csv', 'cost_ledger.json', 'SUMMARY.txt')}
        files.write(self.root / 'manifest.json', self.manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify locked inputs and software on CPU only')
    parser.add_argument('--root', type=Path, help='New result directory for a formal A159 run')
    parser.add_argument('--data', type=Path, default=os.environ.get('A159_DATA', frozen.DATA))
    parser.add_argument('--checkpoint', type=Path, default=os.environ.get('A159_CHECKPOINT', frozen.CHECKPOINT))
    parser.add_argument('--motion-kernel', type=Path, default=os.environ.get('A159_MOTION_KERNEL', frozen.MOTION))
    parser.add_argument('--gpu', type=int, default=os.environ.get('A159_GPU', '0'), help='Physical GPU index')
    args = parser.parse_args()
    data, checkpoint, motion = (path.resolve() for path in (args.data, args.checkpoint, args.motion_kernel))
    if args.gpu < 0:
        parser.error('Use a nonnegative physical GPU index')
    if args.check:
        config, manifest = dict(tasks={}), {}
        qualify(data, checkpoint, motion, config, manifest)
        qualify_software(config, manifest)
        print(json.dumps(dict(status='passed', experiment='A159', commit=config['commit'],
                              images=manifest['images'], checkpoint=manifest['checkpoint'],
                              motion_kernel=manifest['motion_kernel'], software=config['software']['packages'],
                              lpips_weights=manifest['software_sources']['lpips_weights']),
                         indent=2, allow_nan=False))
        return
    if args.root is None:
        parser.error('Formal A159 requires --root')
    root = args.root.resolve()
    stores = (ev.PROJECTS.parent, a156.ROOT, a156.a154.ROOT, a156.a154.parent.ROOT,
              a156.a154.transfer.ROOT, Path(rt.runtime.rules.ROOT), data, checkpoint, motion)
    if any(root.is_relative_to(store) or store.is_relative_to(root) for store in stores):
        parser.error('A159 needs a new result directory disjoint from checkout and frozen inputs')
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / '.a159.lock'):
        if any(path.name not in ('run.log', '.a159.lock') for path in root.iterdir()):
            parser.error('A159 refuses to overwrite an existing result directory')
        run = Run(root, args.gpu)
        try:
            run.persist()
            run.execute(data, checkpoint, motion)
        except BaseException as error:
            if run.status['branch'] == 'pending':
                run.gate['branch'] = run.status['branch'] = 'stop'
            run.status.update(status='failed', error=repr(error))
            raise
        finally:
            run.finish()


if __name__ == '__main__':
    main()
