"""A157: paired four-arm ZAPS comparisons at two new measurement-noise levels."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import time

from utils import diag_a156_frozen_strong_scalar_2x2 as a156
from utils.a54_session import exclusive

ev, rt, files = a156.ev, a156.rt, a156.files
A156 = '0c762c4671a5bc1bad5e29cc1056ba33cd1748ae'
LEVELS = {'n025': .025, 'n100': .1}
CELLS = tuple((task, level) for task in ev.TASKS for level in LEVELS)
EFFECTS = (*a156.COMPARISONS, 'K1_one_minus_original')
CASE_COST = dict(forwards=390, optimizer_backward_completed=13)
OBSERVATION_SOURCE = 'generated_A157_clean_plus_scaled_normal'
ARM_ORDER = rt.ARMS


def measurement_seed(image_id):
    return 157000 + int(image_id)


def new_case(reference, level):
    seed = measurement_seed(reference['image_id'])
    return dict(reference, level=level, sigma=LEVELS[level], measurement_seed=seed,
                key=f"{reference['task']}_{reference['image_id']}_{level}_s{seed}")


def load_reference_observation(folder, case, audit):
    """Authenticate the old observation for comparison only."""
    path = folder / 'observation.pt'
    audit.update(path=str(path), sigma=case['sigma'], measurement_seed=case['measurement_seed'],
                 case_key=case['key'], used_for_sampling=False)
    if not path.exists():
        audit['status'] = 'unavailable'
        return None
    audit['status'] = 'invalid'
    saved, audit['run'] = ev.read_source(folder / 'run.json')
    tensor = ev.load_observation(path)
    audit['artifact'] = ev.ref(path)
    files.require(saved['case'] == case and saved['status'] == 'complete' and
                  saved['artifacts']['observation.pt'] == audit['artifact']['sha256'],
                  f"{case['key']}: A154 observation provenance differs")
    audit.update(status='verified', tensor=rt.tensor_id(tensor))
    return tensor


def geometry(case, device, kernel, counts):
    import torch

    op = rt.make_operator(case, device, kernel, counts)
    generator = torch.Generator(device='cpu').manual_seed(156000)
    x = torch.randn((1, 3, 256, 256), generator=generator).to(device)
    hx = op.H(x)
    u = hx + .125 * torch.randn(x.shape, generator=generator).to(device)
    lhs = float((hx.double() * u).sum())
    rhs = float((op.transpose(u).double() * x).sum())
    finite = math.isfinite(lhs) and math.isfinite(rhs)
    return dict(passed=finite and abs(lhs - rhs) <= 2e-5 * max(1., abs(lhs), abs(rhs)),
                lhs=lhs if finite else None, rhs=rhs if finite else None, kernel=rt.tensor_id(op.kernel))


def standard_noise(clean, seed):
    import torch

    generator = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn(clean.shape, dtype=clean.dtype, device='cpu', generator=generator)


def measurement(clean, normal, sigma, archived):
    """Measure the realized noise against the clean signal using float64 subtraction."""
    import torch

    y = clean + sigma * normal
    observed = y.double() - clean.double()
    rms = float(observed.square().mean().sqrt())
    expected = sigma * float(normal.double().square().mean().sqrt())
    max_error = float((observed - sigma * normal.double()).abs().max())
    files.require(max_error <= 5e-7 and abs(rms - expected) <= 5e-7 and abs(rms / sigma - 1.) <= .02,
                  f'A157 measured noise does not match σ={sigma}: rms={rms}, max_error={max_error}')
    equals_archive = None if archived is None else torch.equal(y, archived)
    files.require(equals_archive is not True, 'A157 generated observation equals the old A154 observation')
    return y, dict(sigma=sigma, measured_noise_rms=rms, expected_noise_rms=expected,
                   noise_roundoff_max_abs=max_error, equals_A154_archive=equals_archive,
                   observation_tensor=rt.tensor_id(y))


def pair_row(case, state):
    evidence = state['observation_evidence']
    row = dict(level=case['level'], sigma=case['sigma'], measurement_seed=case['measurement_seed'],
               observation_sha256=evidence['observation_tensor']['sha256'],
               standard_noise_sha256=evidence['standard_noise_tensor']['sha256'],
               measured_noise_rms=evidence['measured_noise_rms'],
               reference_case=evidence['A154_reference']['case_key'],
               reference_status=evidence['A154_reference']['status'],
               **a156.pair_row(case['task'], case['image_id'], state))
    for metric in ev.METRICS:
        row[f'K1_one_minus_original_{metric}'] = row[f'one_K1_{metric}'] - row[f'original_K1_{metric}']
    return row


def cell_decision(stats):
    psnr = stats['effects']['D_one']['psnr']
    if psnr['mean'] > 0 and psnr['strict_wins'] >= 6:
        return 'positive_support'
    if psnr['mean'] <= 0 and psnr['strict_wins'] <= 5:
        return 'nonpositive_or_reversed'
    return 'uncertain'


class Run(a156.Run):
    experiment = 'A157'

    def __init__(self, root, parent, gpu):
        super().__init__(root, parent, gpu)
        self.status['experiment'] = self.experiment
        self.gate['tasks'] = {task: dict(frozen_inputs_passed=False, cases={}, errors=[],
                             shared_inputs={}, formal={level: dict.fromkeys(ev.IDS, 'pending') for level in LEVELS})
                             for task in ev.TASKS}
        del self.config['replay_limits']
        self.config.update(experiment=self.experiment, levels=LEVELS, baseline=A156,
                           observation_model='y = H(x) + sigma * e; e is float32 CPU standard normal',
                           observation_seed='157000 + image index; shared across levels and operators',
                           sampling_seed='1000 + image index (A156 lock)',
                           order='task, image, sigma; arm order shifted by task + image + sigma index',
                           clocks=dict(method='CUDA-synchronized shared prefix plus individual suffix',
                                       comparisons='within batch, task, sigma and image'))
        self.manifest['a156_baseline'] = A156
        del self.ledger['replay']

    def case_slot(self, case):
        return case['key']

    def paired_counts(self):
        counts = Counter((row['task'], row['level']) for row in self.rows)
        return {f'{task}/{level}': counts[task, level] for task, level in CELLS}

    def preflight_files(self):
        configs, kernels, digests = {}, {}, {}
        for task in ev.TASKS:
            gate = self.gate['tasks'][task]
            manifest = self.manifest['tasks'][task] = {}
            try:
                folder = self.parent / f'holdout_zaps_{task}'
                cfg = ev.frozen_config(folder, task, manifest)
                kernels[task] = ev.qualify_files(cfg, manifest, digests)
                configs[task] = cfg
                self.config['tasks'][task] = dict(A154_reference=cfg, sampler=rt.runtime.rules.configuration(task),
                                                  cases=[new_case(case, level) for case in cfg['cases']
                                                         for level in LEVELS])
                gate['frozen_inputs_passed'] = True
            except ev.CASE_ERRORS as error:
                gate['errors'].append(repr(error))
        files.require(len(configs) == len(ev.TASKS), 'A157 frozen A154 input qualification failed; see gate.json')
        first, second = (configs[task] for task in ev.TASKS)
        files.require(first['checkpoint']['sha256'] == second['checkpoint']['sha256'] and
                      [c['image_sha256'] for c in first['cases']] == [c['image_sha256'] for c in second['cases']],
                      'A157 cross-task checkpoint or image identities differ')
        return configs, kernels

    def prepare_inputs(self, configs, kernels, device):
        import torch
        from modules.main_single import load_image_as_tensor

        diagnostic = self.ledger['preflight']['observation_and_geometry']
        started = time.perf_counter()
        prepared = {}
        noise_ids = {}
        try:
            with torch.no_grad():
                for task in ev.TASKS:
                    cfg, kernel = configs[task], kernels[task]
                    gate = self.gate['tasks'][task]
                    gate['geometry'] = geometry(cfg['cases'][0], device, kernel, diagnostic['counts'])
                    files.require(gate['geometry']['passed'], f'{task}: physical adjoint check failed')
                    parent_cases = self.parent / f'holdout_zaps_{task}' / 'cases'
                    for reference in cfg['cases']:
                        image_id = reference['image_id']
                        entry = gate['shared_inputs'][image_id] = dict(A154_reference={})
                        try:
                            truth = load_image_as_tensor(reference['image'])
                            op = rt.make_operator(reference, device, kernel, diagnostic['counts'])
                            clean = op.H(truth.to(device)).cpu()
                            normal = standard_noise(clean, measurement_seed(image_id))
                            normal_id = rt.tensor_id(normal)
                            files.require(noise_ids.setdefault(image_id, normal_id) == normal_id,
                                          f'{image_id}: cross-task standard noise differs')
                            archived = load_reference_observation(parent_cases / reference['key'], reference,
                                                                  entry['A154_reference'])
                            folder = self.root / 'inputs' / task / image_id
                            folder.mkdir(parents=True)
                            source = folder / 'measurement_basis.pt'
                            torch.save(dict(clean=clean, standard_noise=normal), source)
                            entry.update(artifact=ev.ref(source), clean_tensor=rt.tensor_id(clean),
                                         standard_noise_tensor=normal_id)
                            observations = set()
                            for level in LEVELS:
                                case = new_case(reference, level)
                                row = gate['cases'][case['key']] = dict(observation_source=OBSERVATION_SOURCE,
                                                                        status='checking', case=case)
                                y, evidence = measurement(clean, normal, case['sigma'], archived)
                                observations.add(evidence['observation_tensor']['sha256'])
                                row.update(status='passed', evidence=dict(entry, **evidence))
                                prepared[case['key']] = (truth, y)
                            files.require(len(observations) == len(LEVELS),
                                          f'{task}/{image_id}: A157 noise levels share identical observations')
                            entry['status'] = 'passed'
                        except BaseException as error:
                            entry.update(status='failed', error=repr(error))
                            raise
        finally:
            diagnostic['wall_seconds'] = time.perf_counter() - started
            self.persist()
        return prepared

    def formal(self, model, configs, kernels, prepared):
        self.status['stage'] = 'formal'
        for task_index, task in enumerate(ev.TASKS):
            cfg, gate = configs[task], self.gate['tasks'][task]
            for index, reference in enumerate(cfg['cases']):
                initial = None
                for noise_index, level in enumerate(LEVELS):
                    case = new_case(reference, level)
                    key, image_id = case['key'], case['image_id']
                    check = gate['formal'][level][image_id] = dict(status='running')
                    offset = (task_index + index + noise_index) % len(ARM_ORDER)
                    arms = ARM_ORDER[offset:] + ARM_ORDER[:offset]
                    try:
                        truth, y = prepared[key]
                        evidence = gate['cases'][key]['evidence']
                        state = self.run_case('formal', cfg, case, truth, y, kernels[task], model, arms,
                                              observation_evidence=evidence)
                        files.require(state['actual_model_cost'] == CASE_COST, 'A157 shared case budget differs')
                        files.require(initial is None or initial == state['prefix']['initial'],
                                      f'{task}/{image_id}: sampler initialization differs across noise levels')
                        initial = state['prefix']['initial']
                        self.rows.append(pair_row(case, state))
                        check.update(status='passed', run=self.manifest['case_runs'][f'formal/{task}/{key}'])
                    except BaseException as error:
                        check.update(status='failed', error=repr(error))
                        raise
                    finally:
                        self.persist()
        expected = {(task, level, image_id) for task, level in CELLS for image_id in ev.IDS}
        completed = {(row['task'], row['level'], row['image_id']) for row in self.rows}
        files.require(completed == expected and len(self.rows) == len(expected), 'A157 paired coverage differs')
        counts = self.status['cost_by_stage']['formal']['counts']
        forwards, backwards = len(expected) * CASE_COST['forwards'], len(expected) * CASE_COST['optimizer_backward_completed']
        files.require(counts['forward_attempts'] == counts['forwards'] == forwards and
                      counts['optimizer_backward_attempts'] == counts['optimizer_backward_completed'] == backwards and
                      counts['input_vjp_attempts'] == counts['input_jvp_attempts'] == 0, 'A157 batch budget differs')

    def execute(self):
        import torch
        from modules.diffusion_model import FFHQDiffusionModel
        from utils.a67_model_freeze import frozen_network
        from utils.historical_ffhq_runtime import precision

        commit = self.config['commit'] = ev.git('rev-parse', 'HEAD')
        files.require(ev.git('rev-parse', 'HEAD^') == A156 and
                      not ev.git('status', '--porcelain', '--untracked-files=no'),
                      'A157 requires a clean checkout directly on the locked A156 revision')
        self.manifest['code'] = dict(commit=commit, tree=ev.git('rev-parse', 'HEAD^{tree}'),
                                     entrypoints={p.name: ev.ref(p) for p in map(Path, (
                                         __file__, a156.__file__, ev.__file__, rt.__file__))})
        self.status['stage'] = 'preflight_files'
        configs, kernels = self.preflight_files()
        self.status['stage'] = 'preflight_environment'
        self.persist()
        software, self.manifest['software_sources'] = ev.software_environment(torch)
        self.config['resources'] = a156.a154.panel.admission.check(torch, self.root)
        # Initialize Adam's lazy TorchDynamo import before A156's VJP/JVP guards.
        torch.optim.Adam([torch.zeros((), device='cpu', requires_grad=True)])
        with precision('LEGACY_IEEE') as policy:
            device = ev.device_environment(torch, self.gpu, policy)
            files.require(device['default_dtype'] == 'torch.float32', 'A157 requires A156 float32')
            self.config['environment'] = dict(software=software, device=device)
            self.status['stage'] = 'preflight_observations'
            prepared = self.prepare_inputs(configs, kernels, 'cuda:0')
            self.set_branch('same_batch_four_arms')
            self.status['stage'] = 'load_model'
            self.persist()
            model = FFHQDiffusionModel(configs[ev.TASKS[0]]['checkpoint']['path'], device='cuda:0')
            model.model.eval()
            files.require(all(p.dtype == torch.float32 for p in model.model.parameters()), 'FFHQ model dtype differs')
            with frozen_network(model.model):
                self.formal(model, configs, kernels, prepared)
        self.status.update(status='complete', stage='complete')

    def finish(self):
        self.persist()
        groups = {}
        text = [f'A157 {self.status["status"]} | {self.status["branch"]}',
                a156.COHORT,
                f'commit={self.config.get("commit", "unavailable")} A156={A156} root={self.root}',
                f'run.log={self.root / "run.log"}',
                'A157 uses fresh observations for every arm; A154 σ=0.05 observations are reference evidence.',
                f'planned: 15600F/520B shared batch; method per arm 300F/10B, 0 input VJP/JVP; '
                f'wall={self.status["actual_wall_seconds"]:.1f}s',
                f'actual={self.status["actual_cost"]}; lower_bound={self.status["cost_is_lower_bound"]}']
        if 'error' in self.status:
            text.append(f'failure ({self.status["stage"]}): {self.status["error"]}')
        for task, level in CELLS:
            rows = [r for r in self.rows if (r['task'], r['level']) == (task, level)]
            stats = a156.group(rows, EFFECTS)
            gate = self.gate['tasks'][task]
            references = Counter(row['A154_reference'].get('status', 'pending')
                                 for row in gate.get('shared_inputs', {}).values())
            decision = cell_decision(stats) if self.status['status'] == 'complete' else 'gate_failed'
            stats.update(sigma=LEVELS[level], decision=decision, A154_references=dict(references))
            groups[f'{task}/{level}'] = stats
            text.append(f'{task} σ={LEVELS[level]:g}: {stats["images"]}/10 paired, {decision}; '
                        f'frozen={gate["frozen_inputs_passed"]}, geometry={gate.get("geometry", {}).get("passed")}, '
                        f'A154 reference={dict(references)}')
            for effect, metrics in stats['effects'].items():
                values = []
                for name in ('psnr', 'ssim', 'lpips'):
                    m = metrics[name]
                    values.append(f'{name.upper()} {m["mean"]:+.6f} '
                                  f'wins={m["strict_wins"]}/{stats["images"]} ({m["strict_win_rate"]:.0%}) '
                                  f'ties={m["ties"]} worst={m["worst_id"]} ({m["worst"]:+.6f})')
                text.append(f'  {effect}: ' + ' | '.join(values))
            for arm, arm_stats in stats['arms'].items():
                text.append(f'  {arm}: mean method time {arm_stats["method_seconds_mean"]:.2f}s; '
                            f'GPU occupancy={arm_stats["timing_status"]}')
            for mode, clock in stats['clock'].items():
                text.append(f'  {mode}: median paired K1/Scalar {clock["median_paired_k1_over_scalar"]:.3f}x; '
                            f'pairs without sampled co-occupancy={clock["both_no_other_pid_sampled"]}/{stats["images"]}; '
                            f'median on those pairs={clock["unshared_median"]}')
        files.write(self.root / 'summary.json', dict(**self.status, groups=groups, method_equivalent=a156.METHOD))
        with (self.root / 'paired_per_image.csv').open('w', newline='') as handle:
            columns = list(self.rows[0]) if self.rows else ['task', 'level', 'sigma', 'image_id', 'observation_source']
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(self.rows)
        (self.root / 'SUMMARY.txt').write_text('\n'.join(text) + '\n')
        self.manifest['run_log'] = str(self.root / 'run.log')
        self.manifest['outputs'] = {name: ev.ref(self.root / name) for name in (
            'status.json', 'gate.json', 'resolved_config.json', 'summary.json', 'paired_per_image.csv',
            'cost_ledger.json', 'SUMMARY.txt')}
        files.write(self.root / 'manifest.json', self.manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--parent', type=Path, default=a156.a154.ROOT, help='Read-only native A154 result root')
    parser.add_argument('--gpu', type=int, required=True, help='Physical index matching CUDA_VISIBLE_DEVICES')
    args = parser.parse_args()
    root, parent = args.root.resolve(), args.parent.resolve()
    a154 = a156.a154
    protected = (parent, a154.ROOT, a156.ROOT, a154.parent.ROOT, a154.transfer.ROOT,
                 Path(rt.runtime.rules.ROOT), ev.PROJECTS.parent)
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected):
        parser.error('A157 requires a new result root disjoint from checkouts and reference stores')
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / '.a157.lock'):
        if any(p.name not in ('run.log', '.a157.lock') for p in root.iterdir()):
            parser.error('A157 refuses to overwrite an existing result directory')
        run = Run(root, parent, args.gpu)
        try:
            run.persist()
            run.execute()
        except BaseException as error:
            if run.status['branch'] == 'pending':
                run.set_branch('stop')
            run.status.update(status='failed', error=repr(error))
            raise
        finally:
            run.finish()


if __name__ == '__main__':
    main()
