"""Run the frozen A156 two-task, two-target comparison in one result root."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import pickle
import statistics
import time
import traceback

from utils import a156_frozen_scalar_evidence as ev
from utils import a156_frozen_scalar_runtime as rt
from utils.a54_session import exclusive

a154, files = rt.a154, rt.files
ROOT = a154.ROOT.with_name('diag_a156_frozen_strong_scalar_2x2')
METHOD = dict(forwards=300, optimizer_backward_completed=10, input_vjp_attempts=0, input_jvp_attempts=0)
COMPARISONS = ('D_original', 'D_one', 'scalar_one_minus_original', 'interaction')
OBS_ERRORS = (*ev.CASE_ERRORS, EOFError, pickle.UnpicklingError)
COHORT = '相对 A117 开发集的冻结确认组，曾用于 A152/A154'
OPERATOR_COST = ('H', 'Ht', 'dwt_analysis', 'dwt_synthesis', 'k1_accepted')


def choose_branch(gate):
    tasks = [gate['tasks'][task] for task in ev.TASKS]
    if not all(item['frozen_inputs_passed'] for item in tasks):
        return 'stop'
    if all(item['environment_passed'] and item['replay'].get('passed') and
           set(item['cases']) == set(ev.IDS) and all(row['eligible'] for row in item['cases'].values())
           for item in tasks):
        return 'historical_reuse'
    return 'same_batch_four_arms'


def qualify_observation(folder, case, truth, device, kernel, history, gate, cost):
    import torch

    folder.mkdir(parents=True)
    generated_path = folder / 'observation.pt'
    cost['H'] += 1
    a154.parent.observation(folder, 'zaps', case, truth, device, kernel)
    generated = ev.load_observation(generated_path)
    gate['regenerated_observation'] = dict(**ev.ref(generated_path), tensor=rt.tensor_id(generated))
    if 'observation' in history:
        path = history['observation']
        try:
            documented = gate['archived_observation']
            files.require(files.digest(path) == documented['sha256'], 'A154 observation changed since preflight')
            archived = ev.load_observation(path)
            documented['tensor'] = rt.tensor_id(archived)
            same = torch.equal(archived, generated)
            gate['observation_comparison'] = dict(exact=same, dtype_equal=archived.dtype == generated.dtype,
                                                  shape_equal=archived.shape == generated.shape)
            if not same:
                gate['errors'].append('Verified frozen A154 observation differs in value from regeneration')
            gate['observation_source'] = 'verified_A154_archive'
            return archived.to(device)
        except OBS_ERRORS as error:
            gate['errors'].append(f'Unreadable or changed frozen archive: {error}')
    gate['observation_comparison'] = dict(exact=False, reason='verified A154 tensor unavailable')
    gate['observation_source'] = 'regenerated_by_A154_protocol'
    return generated.to(device)


def pair_row(task, image_id, case, history=None):
    arms = dict(case['arms'])
    if history is not None:
        arms.update({f'original_{arm}': history[arm] for arm in ev.ORIGINAL_ARMS})
    row = dict(task=task, image_id=image_id, observation_source=case['observation_source'])
    metrics = {arm: ev.metric_values(arms[arm]) for arm in rt.ARMS}
    for arm in rt.ARMS:
        for key in ('source', 'full_seconds', 'timing_status', 'physical_updates'):
            row[f'{arm}_{key}'] = arms[arm][key]
        row.update({f'{arm}_{key}': value for key, value in metrics[arm].items()})
    for metric in ev.METRICS:
        original = metrics['original_K1'][metric] - metrics['original_SCALAR'][metric]
        one = metrics['one_K1'][metric] - metrics['one_SCALAR'][metric]
        row.update({f'D_original_{metric}': original, f'D_one_{metric}': one,
                    f'scalar_one_minus_original_{metric}': metrics['one_SCALAR'][metric] - metrics['original_SCALAR'][metric],
                    f'interaction_{metric}': one - original})
    return row


def group(rows, comparisons=COMPARISONS):
    result = dict(images=len(rows), effects={}, arms={}, clock={})
    if not rows:
        return result
    for effect in comparisons:
        result['effects'][effect] = {}
        for metric in ev.METRICS:
            key = f'{effect}_{metric}'
            orientation = 1 if metric in ('psnr', 'ssim') else -1
            deltas = [row[key] for row in rows]
            worst = min(rows, key=lambda row: row[key] * orientation)
            wins = sum(value * orientation > 0 for value in deltas)
            result['effects'][effect][metric] = dict(mean=statistics.mean(deltas), strict_wins=wins,
                                                     strict_win_rate=wins / len(rows),
                                                     ties=deltas.count(0), worst_id=worst['image_id'], worst=worst[key])
    for arm in rt.ARMS:
        result['arms'][arm] = dict(quality={metric: statistics.mean(row[f'{arm}_{metric}'] for row in rows)
                                            for metric in ev.METRICS},
                                   method_equivalent=METHOD,
                                   method_seconds_mean=statistics.mean(row[f'{arm}_full_seconds'] for row in rows),
                                   physical_updates_mean=statistics.mean(row[f'{arm}_physical_updates'] for row in rows),
                                   timing_status=dict(Counter(row[f'{arm}_timing_status'] for row in rows)),
                                   source=dict(Counter(row[f'{arm}_source'] for row in rows)))
    for mode in ('original', 'one'):
        scalar, k1 = f'{mode}_SCALAR', f'{mode}_K1'
        stable = [row for row in rows if all(row[f'{arm}_timing_status'] == 'no_other_pid_sampled' for arm in (scalar, k1))]

        def ratio(row):
            return row[f'{k1}_full_seconds'] / row[f'{scalar}_full_seconds']

        result['clock'][mode] = dict(median_paired_k1_over_scalar=statistics.median(map(ratio, rows)),
                                     both_no_other_pid_sampled=len(stable),
                                     unshared_median=statistics.median(map(ratio, stable)) if stable else None)
    return result


def interpretation(groups):
    psnr = [groups[task]['effects']['D_one']['psnr'] for task in ev.TASKS]
    same_direction = all(groups[task]['effects']['D_one']['ssim']['mean'] >= 0 and
                         groups[task]['effects']['D_one']['lpips']['mean'] <= 0 for task in ev.TASKS)
    if all(row['mean'] > 0 and row['strict_wins'] >= 6 for row in psnr):
        return dict(outcome='positive_support', three_metrics_same_direction=same_direction)
    if all(row['mean'] <= 0 and row['strict_wins'] <= 5 for row in psnr):
        return dict(outcome='nonpositive_or_reversed', three_metrics_same_direction=False,
                    original_positive={task: groups[task]['effects']['D_original']['psnr']['mean'] > 0 for task in ev.TASKS},
                    one_direction={task: 'reversed' if item['mean'] < 0 else 'flat' for task, item in zip(ev.TASKS, psnr)})
    return dict(outcome='uncertain', three_metrics_same_direction=False)


class Run:
    experiment = 'A156'

    def __init__(self, root, parent, gpu):
        self.root, self.parent, self.gpu = root, parent, gpu
        self.started = time.perf_counter()
        self.status = dict(experiment='A156', status='running', stage='preflight', branch='pending',
                           cost_is_lower_bound=False)
        self.gate = dict(branch='pending', tasks={task: dict(frozen_inputs_passed=False, environment_passed=False,
                         cases={image_id: dict(eligible=False, errors=[]) for image_id in ev.IDS},
                         errors=[], replay={}, formal={}) for task in ev.TASKS})
        self.config = dict(experiment='A156', evidence_class='experiment_protocol', cohort=COHORT, tasks={},
                           arms=rt.ARMS, method_equivalent=METHOD, replay_limits=ev.LIMITS,
                           clocks=dict(A156='CUDA-synchronized prefix plus suffix including trace instrumentation',
                                       A154='archived A154 method time', comparisons='within target and batch'),
                           precision='LEGACY_IEEE', optimizer=dict(epochs_shared=9, loss='mean_mse',
                           clip_grad_norm=1., zeta_min=1e-6, returned_output='before_final_optimizer_update'))
        self.manifest = dict(parent_root=str(parent), parent_baseline=ev.PARENT, tasks={}, case_runs={})
        self.ledger = {'preflight': {'observation_and_geometry': dict(counts=dict.fromkeys(rt.COST, 0))},
                       'replay': {}, 'formal': {}}
        self.rows = []

    def persist(self):
        total = dict.fromkeys(rt.COST, 0)
        self.status['cost_by_stage'] = {}
        for stage, phases in self.ledger.items():
            subtotal = {key: sum(phase.get('counts', {}).get(key, 0) for phase in phases.values()) for key in rt.COST}
            self.status['cost_by_stage'][stage] = dict(counts=subtotal,
                                                      phase_wall_seconds=sum(p.get('wall_seconds', 0.) for p in phases.values()))
            for key, value in subtotal.items():
                total[key] += value
        self.status.update(actual_cost=total, actual_wall_seconds=time.perf_counter() - self.started,
                           cost_is_lower_bound=any(p.get('status') == 'failed' for phases in self.ledger.values()
                                                   for p in phases.values()),
                           paired_images={task: sum(row['task'] == task for row in self.rows) for task in ev.TASKS})
        for name, value in (('status', self.status), ('resolved_config', self.config), ('manifest', self.manifest),
                            ('gate', self.gate), ('cost_ledger', self.ledger)):
            files.write(self.root / f'{name}.json', value)

    def set_branch(self, branch):
        self.gate['branch'] = self.status['branch'] = branch
        self.persist()

    def preflight_files(self):
        cases, configs, kernels, digests = {}, {}, {}, {}
        for task in ev.TASKS:
            folder = self.parent / f'holdout_zaps_{task}'
            gate = self.gate['tasks'][task]
            manifest = self.manifest['tasks'][task] = {}
            histories = cases[task] = {}
            try:
                cfg = ev.frozen_config(folder, task, manifest)
                configs[task] = cfg
                self.config['tasks'][task] = dict(parent=cfg, sampler=rt.runtime.rules.configuration(task),
                    operator=('61x61 Gaussian σ=3 zero padding 30 with symmetric adjoint' if task == 'gaussian_deblur'
                              else 'A102 61x61 motion kernel zero padding 30 with flipped-kernel adjoint'))
            except ev.CASE_ERRORS as error:
                gate['errors'].append(f'Frozen config: {error}')
                for row in gate['cases'].values():
                    row['errors'].append('Cannot associate history with the frozen A154 case identities')
                continue
            try:
                kernels[task] = ev.qualify_files(cfg, manifest, digests)
                gate['frozen_inputs_passed'] = True
            except ev.CASE_ERRORS as error:
                gate['errors'].append(f'Frozen files: {error}')
            try:
                summary = ev.inspect_summary(folder, cfg, task, gate)
            except ev.CASE_ERRORS as error:
                gate['errors'].append(f'A154 summary: {error}')
                summary = {}
            for case in cfg['cases']:
                key, image_id = case['key'], case['image_id']
                histories[image_id] = ev.inspect_case(folder / 'cases' / key, cfg, case, summary.get(key),
                                                       gate['cases'][image_id])
        if all(self.gate['tasks'][task]['frozen_inputs_passed'] for task in ev.TASKS):
            left, right = (configs[task] for task in ev.TASKS)
            if left['checkpoint']['sha256'] != right['checkpoint']['sha256'] or [c['image_sha256'] for c in left['cases']] != [c['image_sha256'] for c in right['cases']]:
                for task in ev.TASKS:
                    self.gate['tasks'][task]['frozen_inputs_passed'] = False
                    self.gate['tasks'][task]['errors'].append('Cross-task image or FFHQ weight hashes disagree')
        self.persist()
        return configs, kernels, cases

    def preflight_observations(self, configs, kernels, histories, evidence, model_device, environment):
        import torch
        from modules.main_single import load_image_as_tensor

        truths, observations = {}, {}
        diagnostic = self.ledger['preflight']['observation_and_geometry']
        started = time.perf_counter()
        try:
            for task in ev.TASKS:
                cfg, gate = configs[task], self.gate['tasks'][task]
                kernel = kernels[task]
                try:
                    ev.historical_environment(evidence, task, self.manifest['tasks'][task], gate, environment)
                    gate['environment_passed'] = True
                except ev.CASE_ERRORS as error:
                    gate['errors'].append(f'Historical compatibility: {error}')
                try:
                    # The actual convolution and its adjoint, including zero padding.
                    op = rt.make_operator(cfg['cases'][0], model_device, kernel, diagnostic['counts'])
                    generator = torch.Generator().manual_seed(156000)
                    x = torch.randn((1, 3, 256, 256), generator=generator).to(model_device)
                    hx = op.H(x)
                    u = hx + .125 * torch.randn(x.shape, generator=generator).to(model_device)
                    lhs, rhs = float((hx.double() * u).sum()), float((op.transpose(u).double() * x).sum())
                    finite = all(math.isfinite(value) for value in (lhs, rhs))
                    passed = finite and abs(lhs - rhs) <= 2e-5 * max(1., abs(lhs), abs(rhs))
                    gate['geometry'] = dict(passed=passed, lhs=lhs if finite else None, rhs=rhs if finite else None,
                                            kernel=rt.tensor_id(op.kernel))
                    files.require(passed, f'{task}: frozen physical adjoint check failed')
                except ev.CASE_ERRORS as error:
                    gate['errors'].append(str(error))
                    gate['frozen_inputs_passed'] = False
                for case in cfg['cases']:
                    image_id = case['image_id']
                    row, history = gate['cases'][image_id], histories[task][image_id]
                    row['rng_source'] = dict(sampling_seed=case['seed'], observation_seed=case['measurement_seed'],
                        restore='A154 shared_prefix_feedback_runtime.run_suffix restores prefix CPU and CUDA RNG',
                        historical_rng_saved=False)
                    try:
                        truth = load_image_as_tensor(case['image'])
                        folder = self.root / 'inputs' / task / image_id
                        observation = qualify_observation(folder, case, truth, model_device, kernel, history, row,
                                                          diagnostic['counts'])
                        row['eligible'] = 'arms' in history and not row['errors'] and row['observation_comparison']['exact']
                        truths[task, image_id], observations[task, image_id] = truth, observation.cpu()
                    except OBS_ERRORS as error:
                        gate['frozen_inputs_passed'] = False
                        row['errors'].append(f'Frozen observation input failed: {error}')
                    self.persist()
        finally:
            diagnostic['wall_seconds'] = time.perf_counter() - started
            self.persist()
        return truths, observations

    def run_case(self, stage, cfg, case, truth, y, kernel, model, arms, history=None, replay=None,
                 *, observation_evidence=None, audit_trace=None):
        import torch

        task, image_id = case['task'], case['image_id']
        folder = self.root / ('replays' if stage == 'replay' else 'cases') / task / case['key']
        folder.mkdir(parents=True)
        gate = self.gate['tasks'][task]['cases'][image_id]
        artifact = folder / 'observation.pt'
        state = dict(case=case, arms={}, phases={}, artifacts={}, status='running',
                     observation_source=gate['observation_source'], arm_order=arms,
                     device=self.config['environment']['device'])
        path = folder / 'run.json'

        def persist():
            files.write(path, state)
            self.persist()

        def phase(name):
            record = state['phases'][name] = {}
            self.ledger[stage][f'{task}/{image_id}/{name}'] = record
            return rt.counted_phase(model, record, persist, self.gpu)

        def check_observation():
            if observation_evidence is not None:
                files.require(rt.tensor_id(y) == observation_evidence['observation_tensor'],
                              'Shared observation differs from preflight')

        synchronize = torch.cuda.synchronize if str(model.device).startswith('cuda') else lambda: None
        try:
            y = y.to(model.device)
            if observation_evidence is not None:
                state['observation_evidence'] = observation_evidence
                check_observation()
            torch.save(dict(y=y.cpu(), mask=None), artifact)
            state['artifacts'][artifact.name] = ev.ref(artifact)['sha256']
            state['observation_tensor'] = rt.tensor_id(y)
            persist()
            with phase('prefix') as count:
                def train():
                    op = rt.make_operator(case, model.device, kernel, count)
                    return rt.runtime.train_prefix(model, op, y, case)

                prefix, prefix_seconds = rt.clock.clocks(synchronize, train)
                check_observation()
                rt.panel.count_budget(count, 270, 9, 0, cfg['grid'] * 9)
                files.require(prefix['nfe_counter'] == 270 and prefix['entry']['tau'].tolist()[::-1] == cfg['grid'] and
                              all(torch.isfinite(prefix['entry'][key]).all().item() for key in ('initial', 'zeta', 'D')) and
                              len(prefix['losses']) == 9 and all(map(math.isfinite, prefix['losses'])),
                              'A156 shared prefix has an invalid grid, budget or value')
                for optimizer_state in prefix['optimizer']['state'].values():
                    files.require(all(torch.isfinite(value).all().item() for value in optimizer_state.values()),
                                  'A156 Adam state is nonfinite')
                state.update(prefix=rt.prefix_id(prefix), prefix_losses=prefix['losses'], prefix_seconds=prefix_seconds)
            paired_rng = None
            for arm in arms:
                print(f'{self.experiment} ARM', stage, task, image_id, arm, flush=True)
                with phase(arm) as count:
                    def sample():
                        op = rt.make_operator(case, model.device, kernel, count)
                        return rt.run_suffix(model, op, y, case, arm, prefix, count)

                    (output, detail), seconds = rt.clock.clocks(synchronize, sample)
                    trace_path = folder / f'{arm}_trace.json'
                    files.write(trace_path, detail)
                    state['artifacts'][trace_path.name] = ev.ref(trace_path)['sha256']
                    check_observation()
                    if audit_trace is not None:
                        audit_trace(arm, detail, state)
                    if stage == 'replay':
                        output_path = folder / f'{arm}_output.pt'
                        torch.save(output, output_path)
                        state['artifacts'][output_path.name] = ev.ref(output_path)['sha256']
                    paired_rng = paired_rng or detail['final_rng']
                    files.require(paired_rng == detail['final_rng'], 'A156 arms have different final CPU/CUDA RNG')
                    prefix_count = state['phases']['prefix']['counts']
                    state['arms'][arm] = dict(source=self.experiment, suffix_seconds=seconds,
                                              **a154.scored(output, truth, prefix_seconds + seconds,
                                                  'unknown', 'zaps', detail['trace']),
                                              method_equivalent=METHOD, entry_rng=detail['entry']['rng'],
                                              method_operator_cost={key: prefix_count[key] + count[key] for key in OPERATOR_COST},
                                              final_rng=paired_rng, output=detail['output'], trace=ev.ref(trace_path))
                    ev.metric_values(state['arms'][arm])
                state['arms'][arm]['timing_status'] = a154.confirmed.timing_status(
                    state['phases']['prefix']['gpu_samples'] + state['phases'][arm]['gpu_samples'])
                persist()
                print(f'{self.experiment} COMPLETE', stage, task, image_id, arm, state['arms'][arm]['quality'], flush=True)
            if stage == 'formal' and replay and 'entry_rng' in replay:
                check = dict(entry_equal=state['prefix']['entry_rng'] == replay['entry_rng'],
                             final_equal=paired_rng == replay['final_rng'],
                             observation_equal=state['observation_tensor'] == replay['observation_tensor'])
                state['replay_same_seed_check'] = check
                files.require(all(check.values()), '00020 replay and formal run differ in observation or CPU/CUDA RNG')
            if history is not None:
                for arm in ev.ORIGINAL_ARMS:
                    reference = history[arm]
                    state['arms'][f'original_{arm}'] = dict(source=reference['source'], historical_arm=arm,
                                                           record=reference['record'], trace=reference['trace'])
            expected = {f'original_{arm}' for arm in ev.ORIGINAL_ARMS} if stage == 'replay' else set(rt.ARMS)
            files.require(set(state['arms']) == expected, 'A156 case arm set differs')
            if observation_evidence is not None:
                files.require(rt.prefix_id(prefix) == state['prefix'], 'Shared prefix changed during suffixes')
            observed = ('forwards', 'optimizer_backward_completed')
            actual = {key: sum(p['counts'][key] for p in state['phases'].values()) for key in observed}
            files.require(actual == dict(forwards=270 + 30 * len(arms), optimizer_backward_completed=9 + len(arms)),
                          'A156 total shared-prefix budget differs')
            state.update(status='complete', paired_rng=paired_rng, actual_model_cost=actual)
        except BaseException as error:
            state.update(status='failed', error=repr(error))
            raise
        finally:
            files.write(path, state)
            self.manifest['case_runs'][f'{stage}/{task}/{image_id}'] = ev.ref(path)
            self.persist()
        return state

    def replay_tasks(self, model, configs, kernels, histories, truths, observations):
        self.status['stage'] = 'replay'
        for task in ev.TASKS:
            image_id = ev.IDS[0]
            gate = self.gate['tasks'][task]
            history, case = histories[task][image_id], configs[task]['cases'][0]
            replay = gate['replay'] = dict(passed=False, image_id=image_id, arms={})
            if 'arms' not in history or gate['cases'][image_id]['observation_source'] != 'verified_A154_archive':
                replay['reason'] = 'A154 00020 reference arms or verified frozen observation unavailable'
                self.persist()
                continue
            try:
                state = self.run_case('replay', configs[task], case, truths[task, image_id], observations[task, image_id],
                                      kernels[task], model, rt.ARMS[:2])
                replay.update(run=self.manifest['case_runs'][f'replay/{task}/{image_id}'],
                              entry_rng=state['prefix']['entry_rng'], final_rng=state['paired_rng'],
                              observation_tensor=state['observation_tensor'])
                for arm in ev.ORIGINAL_ARMS:
                    new = state['arms'][f'original_{arm}']
                    replay['arms'][arm] = dict(**ev.compare_metrics(new, history['arms'][arm]),
                                               entry_rng=new['entry_rng'], final_rng=new['final_rng'], output=new['output'])
                replay['passed'] = all(item['passed'] for item in replay['arms'].values())
            except ev.CASE_ERRORS as error:
                replay['reason'] = repr(error)
                traceback.print_exc()
            self.persist()

    def formal_tasks(self, model, configs, kernels, histories, truths, observations):
        self.status['stage'] = 'formal'
        use_history = self.status['branch'] == 'historical_reuse'
        arms = rt.ARMS[2:] if use_history else rt.ARMS
        for task in ev.TASKS:
            gate = self.gate['tasks'][task]
            for index, case in enumerate(configs[task]['cases']):
                image_id = case['image_id']
                check = gate['formal'][image_id] = dict(passed=False)
                offset = index % len(arms)
                history = histories[task][image_id]['arms'] if use_history else None
                try:
                    state = self.run_case('formal', configs[task], case, truths[task, image_id],
                                          observations[task, image_id], kernels[task], model,
                                          arms[offset:] + arms[:offset], history=history,
                                          replay=gate['replay'] if image_id == ev.IDS[0] else None)
                    self.rows.append(pair_row(task, image_id, state, history))
                    check.update(passed=True, run=self.manifest['case_runs'][f'formal/{task}/{image_id}'])
                except BaseException as error:
                    check['error'] = repr(error)
                    raise
                finally:
                    self.persist()
        files.require([(r['task'], r['image_id']) for r in self.rows] == [(task, image_id) for task in ev.TASKS for image_id in ev.IDS],
                      'A156 formal coverage incomplete')
        cost = self.status['cost_by_stage']['formal']['counts']
        expected = (6600, 220) if use_history else (7800, 260)
        files.require((cost['forwards'], cost['optimizer_backward_completed']) == expected,
                      'A156 actual formal batch cost differs from its branch budget')

    def execute(self, history_evidence):
        import torch
        from modules.diffusion_model import FFHQDiffusionModel
        from utils.a67_model_freeze import frozen_network
        from utils.historical_ffhq_runtime import precision

        self.config['commit'] = ev.git('rev-parse', 'HEAD')
        files.require(ev.git('rev-parse', 'HEAD^') == ev.PARENT and
                      not ev.git('status', '--porcelain', '--untracked-files=no'),
                      'Run A156 from its clean locked checkout, directly based on A154')
        self.manifest['code'] = dict(commit=self.config['commit'], tree=ev.git('rev-parse', 'HEAD^{tree}'),
                                     tracked_sources=ev.git('rev-parse', ev.PARENT + '^{tree}'),
                                     entrypoints={path.name: ev.ref(path) for path in
                                                  (Path(__file__), Path(ev.__file__), Path(rt.__file__))})
        configs, kernels, histories = self.preflight_files()
        if choose_branch(self.gate) == 'stop':
            self.set_branch('stop')
            raise RuntimeError('A154 base input qualification failed (see gate.json)')
        software, software_sources = ev.software_environment(torch)
        self.manifest['software_sources'] = software_sources
        self.config['resources'] = a154.panel.admission.check(torch, self.root)
        with precision('LEGACY_IEEE') as policy:
            device = ev.device_environment(torch, self.gpu, policy)
            files.require(device['default_dtype'] == 'torch.float32', 'A156 requires A154 float32')
            environment = self.config['environment'] = dict(software=software, device=device)
            self.persist()
            truths, observations = self.preflight_observations(configs, kernels, histories, history_evidence,
                                                               'cuda:0', environment)
            if choose_branch(self.gate) == 'stop':
                self.set_branch('stop')
                raise RuntimeError('A154 frozen observations or physical operator failed (see gate.json)')
            model = FFHQDiffusionModel(configs[ev.TASKS[0]]['checkpoint']['path'], device='cuda:0')
            model.model.eval()
            files.require(all(param.dtype == torch.float32 for param in model.model.parameters()), 'FFHQ model dtype differs')
            with frozen_network(model.model):
                self.replay_tasks(model, configs, kernels, histories, truths, observations)
                branch = choose_branch(self.gate)
                self.set_branch(branch)
                if branch == 'historical_reuse':
                    cost = self.status['cost_by_stage']['replay']['counts']
                    files.require((cost['forwards'], cost['optimizer_backward_completed']) == (660, 22),
                                  'A156 reuse-gate replay did not cover its full expected budget')
                self.formal_tasks(model, configs, kernels, histories, truths, observations)
        self.status.update(status='complete', stage='complete')

    def finish(self):
        self.persist()
        groups = {task: group([row for row in self.rows if row['task'] == task]) for task in ev.TASKS}
        decision = interpretation(groups) if self.status['status'] == 'complete' else dict(outcome='gate_failed')
        report = dict(**self.status, groups=groups, interpretation=decision, method_equivalent=METHOD, cohort=COHORT)
        files.write(self.root / 'summary.json', report)
        with (self.root / 'paired_per_image.csv').open('w', newline='') as handle:
            if self.rows:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            else:
                csv.writer(handle).writerow(['task', 'image_id', 'observation_source'])
        self.manifest['run_log'] = str(self.root / 'run.log')
        self.manifest['outputs'] = {name: ev.ref(self.root / name) for name in
                                    ('status.json', 'gate.json', 'resolved_config.json', 'summary.json',
                                     'paired_per_image.csv', 'cost_ledger.json')}
        files.write(self.root / 'manifest.json', self.manifest)
        text = [f'A156 {self.status["status"]} | {self.status["branch"]} | {decision["outcome"]}',
                COHORT, f'commit={self.config.get("commit", "unavailable")} root={self.root}',
                f'run.log={self.root / "run.log"}',
                f'method per arm: 300F/10B, 0 input VJP/JVP; wall={self.status["actual_wall_seconds"]:.1f}s',
                f'actual={self.status["actual_cost"]}; lower_bound={self.status["cost_is_lower_bound"]}']
        for stage, totals in self.status['cost_by_stage'].items():
            cost = totals['counts']
            text.append(f'{stage}: {cost["forwards"]}F/{cost["optimizer_backward_completed"]}B; '
                        f'{totals["phase_wall_seconds"]:.1f}s recorded phases')
        if 'error' in self.status:
            text.append(f'failure: {self.status["error"]}')
        for task in ev.TASKS:
            gate, stats = self.gate['tasks'][task], groups[task]
            eligible = sum(case['eligible'] for case in gate['cases'].values())
            replay = gate['replay']
            text.append(f'{task}: frozen={gate["frozen_inputs_passed"]} historical_cases={eligible}/10 '
                        f'environment={gate["environment_passed"]} replay={replay.get("passed", False)} '
                        f'formal={stats["images"]}/10')
            regenerated = sum(case.get('observation_source') == 'regenerated_by_A154_protocol'
                              for case in gate['cases'].values())
            if regenerated:
                text.append(f'  {regenerated}/10 按 A154 协议重建观测，采用同批比较。')
            for error in gate['errors']:
                text.append(f'  {error}')
            reasons = Counter(error for row in gate['cases'].values() for error in row['errors'])
            if reasons:
                text.append(f'  Historical/input case issues: {sum(reasons.values())}; see gate.json for all 10 cases')
            if replay.get('reason'):
                text.append(f'  Replay: {replay["reason"]}')
            for arm, row in replay.get('arms', {}).items():
                text.append(f'  Replay {arm}: passed={row["passed"]} drift={row["drift"]}')
            for effect, values in stats['effects'].items():
                psnr, ssim, lpips = (values[metric] for metric in a154.METRICS)
                text.append(f'  {effect}: PSNR {psnr["mean"]:+.6f} dB, wins={psnr["strict_wins"]}/{stats["images"]}, '
                            f'ties={psnr["ties"]}, worst={psnr["worst_id"]} ({psnr["worst"]:+.6f} dB); '
                            f'SSIM {ssim["mean"]:+.6f}, LPIPS {lpips["mean"]:+.6f}')
            for arm, row in stats['arms'].items():
                text.append(f'  {arm}: mean method time {row["method_seconds_mean"]:.2f}s; GPU occupancy {row["timing_status"]}')
            for mode, row in stats['clock'].items():
                text.append(f'  {mode}: median within-target K1/Scalar {row["median_paired_k1_over_scalar"]:.3f}x; '
                            f'pairs without sampled co-occupancy {row["both_no_other_pid_sampled"]}/{stats["images"]}')
        if decision.get('three_metrics_same_direction'):
            text.append('两项任务均达到事前 PSNR 判据，平均 SSIM 与 LPIPS 同向。')
        text.append('范围：FFHQ 00020–00029，两项去模糊及固定预算；A117 开发提示与 A154 负例另列。')
        (self.root / 'SUMMARY.txt').write_text('\n'.join(text) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='New A156 run directory')
    parser.add_argument('--parent', type=Path, default=a154.ROOT, help='Read-only native A154 result root')
    parser.add_argument('--gpu', type=int, required=True, help='Physical GPU index (also the sole CUDA_VISIBLE_DEVICES entry)')
    parser.add_argument('--history-evidence', type=Path, help='Contemporaneous A154 environment evidence JSON')
    args = parser.parse_args()
    root, parent = args.root.resolve(), args.parent.resolve()
    protected = (parent, a154.ROOT, a154.parent.ROOT, a154.transfer.ROOT, Path(rt.runtime.rules.ROOT))
    if root == ROOT or any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected):
        parser.error('A156 needs a new run directory disjoint from the parent stores')
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / '.a156.lock'):
        if any(path.name not in ('run.log', '.a156.lock') for path in root.iterdir()):
            parser.error('A156 refuses to overwrite an existing result directory')
        run = Run(root, parent, args.gpu)
        try:
            run.persist()
            run.execute((args.history_evidence or parent / 'environment.json').resolve())
        except BaseException as error:
            if run.status['branch'] == 'pending':
                run.gate['branch'] = run.status['branch'] = 'stop'
            run.status.update(status='failed', error=repr(error))
            raise
        finally:
            run.finish()


if __name__ == '__main__':
    main()
