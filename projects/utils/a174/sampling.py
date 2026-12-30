"""Reuse A173's train_prefix, real K0/K1, final backward, metrics and action counters."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from utils.a173 import runtime as old
from utils.a173.plan import digest, identity, require
from .guard import save, store
from . import device
from utils.historical_ffhq_runtime import precision
from . import diagnostics as diag, reuse, solver
from .plan import BASE, CARD

p0 = old.p0


class Fork(old.Fork):
    def __init__(self, case, meta):
        super().__init__(case, None)
        self.states, self.grams = [], {}
        self.dimension = meta['effective_measurements']

    def response_update(self, arm):
        if arm != 'B':
            return super().response_update(arm)
        indices = iter(range(len(self.grid)-1, -1, -1))

        def update(zaps, op, clean, q, residual, alpha, sigma, counts, *, clean_response):
            i = next(indices)
            t, s = int(zaps.tau[i]), int(zaps.tau[i-1]) if i else -1
            require(t == self.grid[-1-i] and sigma == self.case['sigma'], 'B clock or sigma changed')
            with torch.no_grad():
                gram = {}
                if i == len(self.grid)-1:
                    # One audit response at the common entry only. Never feeds CG.
                    r = solver.closed._informative(residual, op).double()
                    d = solver.closed._informative(
                        op.H(clean + q/alpha.sqrt().clamp(min=1e-8))-clean_response, op).double()
                    gram = old.rt.shrink.select(solver.dot(r,d), solver.energy(r),
                                                solver.energy(d), r.numel(), sigma)
                    reference = self.first_gram(dict(scalar=gram))
                    self.grams = {str(j):reuse.match(g, reference, self.dimension)
                                  for j,g in enumerate(self.references)}
                c = solver.coefficient(zaps.dm.alphas_cumprod, t, s)
                h, point = solver.solve(op, zaps.dwt, zaps.D[i], residual, alpha, sigma, counts)
                correction = c*h
                point.update(coefficient=float(c), autograd_bridge='native_q_straight_through')
                if gram:
                    point['scalar'] = gram
                if diag.probe(self.case) and t in diag.PROBES:
                    self.states.append((zaps.dwt, t, clean.detach(), q.detach(), residual.detach(),
                                        zaps.D[i].detach().clone(), alpha, sigma, h, c, point['objective'][-1]))
            return correction + (q-q.detach()), point, counts
        return update


def verify_b(trace, grid, n, counts, module):
    require([p['t'] for p in trace] == grid and [p['next_t'] for p in trace] == grid[1:]+[-1]
            and trace[-1]['coefficient'] == 1, 'B changed grid or terminal coefficient')
    for j,p in enumerate(trace):
        k = p['updates']
        require(j == p['step'] and n == p['measurements'] and k == len(p['steps']) <= 2 and
                len(p['objective']) == k+1 and (p['stop'] == 'budget_exhausted') == (k == 2) and
                p['p_min'] > 0 and p['coefficient'] > 0, 'Invalid CG ledger')
        for before, after in zip(p['objective'], p['objective'][1:]):
            solver.descent(before, after)
    steps = len(grid)
    products = sum(p['updates'] + int(p['stop']=='tiny_positive_curvature') for p in trace)
    pairs = 2*steps+2*products
    require(module['module_adjoint_actions'] == steps+products and
            module['module_dwt_analysis'] == module['module_dwt_synthesis'] == pairs and
            counts['dwt_analysis'] == counts['dwt_synthesis'] == steps+pairs and
            counts['base_H_actions'] == steps+products+2 and  # entry Gram + loss
            counts['base_adjoint_actions'] == 2*steps+products, 'B physical or DWT ledger mismatch')
    return dict(updates=sum(p['updates'] for p in trace), stops=dict(Counter(p['stop'] for p in trace)),
                max_normal_relative=max(p['normal_relative'] for p in trace),
                mean_normal_relative=sum(p['normal_relative'] for p in trace)/steps,
                mean_J_ratio=sum(p['objective'][-1]/p['objective'][0] if p['objective'][0] else 0.
                                 for p in trace)/steps)


def checked_tensor(path, value):
    """Validate the actual serialization, then bind the file to those bytes."""
    def same(a,b):
        if torch.is_tensor(a):
            require(torch.is_tensor(b) and a.shape==b.shape and a.dtype==b.dtype and
                    torch.isfinite(b).all() and torch.equal(a.detach().cpu(),b),
                    'Tensor serialization mismatch: '+path.name)
        elif isinstance(a,dict):
            require(a.keys()==b.keys(), 'Tensor bundle fields changed')
            for key in a:
                same(a[key],b[key])
        elif isinstance(a,(list,tuple)):
            require(type(a)==type(b) and len(a)==len(b), 'Tensor bundle length changed')
            for x,y in zip(a,b):
                same(x,y)
        else:
            require(a==b, 'Tensor bundle metadata changed')
    buf = io.BytesIO()
    torch.save(value,buf)
    raw = buf.getvalue()
    same(value,reuse.tensor(raw))
    return store(path,raw)


def gallery_digests(case,truth,payload,outputs):
    # Independently render the same images the existing A173 gallery will write.
    from modules.dataset_loader import tensor_to_image
    hashes = {}
    if case['representative']:
        for name,x in dict(GT=truth,OBS=payload['y'],**outputs).items():
            buf = io.BytesIO()
            tensor_to_image(x.squeeze(0),denormalize=True).save(buf,format='PNG')
            hashes['representative/'+case['key']+'_'+name+'.png'] = sha256(buf.getvalue()).hexdigest()
    return hashes


def sample(case, model, truth, kernel, folder, prepared, parent, force_cold=None):
    payload, meta, seal = prepared
    require(identity(meta) == seal and old.TENSOR(truth)['sha256'] == meta['truth_sha256'],
            'Measurement or input changed after qualification')
    old.check_measurement(case, payload, meta)
    meta = deepcopy(meta)
    artifacts = {'observation.pt':checked_tensor(folder/'observation.pt',payload)}
    adapter = Fork(case, meta)
    y = payload['y'].to(model.device)
    size = truth.size(-1)
    sync = torch.cuda.synchronize if y.is_cuda else lambda: None
    grid, n = adapter.grid, adapter.dimension
    sr = case['task'] == 'super_resolution'
    expected = reuse.streams(case, model.device, truth.shape)
    if force_cold is None:
        source, warm = parent.select(case, payload, meta, expected, adapter)
    else:
        source, warm = dict(path='cold', source=str(parent.root), pin=BASE, clock_ok=True,
                            reason=force_cold), None
    journal = dict(phase='entry', counts={}, arms={}, source=source, case=case)
    record = folder/'run.json'
    save(record, journal)

    def operator(device):
        return adapter.operator(case, device, payload['mask'], size=size, kernel=kernel)

    def phase(name, run):
        journal['phase'] = name
        op = operator(model.device)
        try:
            with precision('LEGACY_IEEE') as prec, p0.phase_counters(model, op) as count:
                journal['counts'][name] = count
                journal['precision'] = prec
                result, seconds = p0.clock.clocks(sync, lambda: run(op))
        finally:
            save(record, journal)
        p0.validate_counts(count, 270 if name=='prefix' else 30, 9 if name=='prefix' else 1, grid, sr)
        return result, seconds, count

    path = folder/'prefix.pt'
    if warm:
        prefix, prefix_row = warm['prefix'], warm['row']['prefix']
        artifacts['prefix.pt'] = store(path,warm['raw'])
        require(artifacts['prefix.pt']==source['prefix_sha256'], 'Verified prefix changed')
        # A173 starts the suffix clock with moments already on the sampling
        # device. Keep the uncapturable Adam step counters on CPU.
        for state in prefix['optimizer']['state'].values():
            for key in ('exp_avg','exp_avg_sq'):
                state[key] = state[key].to(model.device)
    else:
        prefix, seconds, count = phase('prefix', lambda op:p0.runtime.train_prefix(
            model, op, y, case, config=adapter.sampler))
        reuse.check_entry(prefix, adapter.sampler, grid, expected)
        prefix_row = dict(counts=count, seconds=seconds)
        journal['prefix_seconds'] = seconds
        artifacts['prefix.pt'] = checked_tensor(path,prefix)
    entry = prefix['entry']
    meta['streams'] = old.independent(entry['initial'], payload['standard_noise'])
    pair = dict(**expected, prefix_artifact=artifacts['prefix.pt'], suffix_rng_by_arm={},
                adam_verified=True, first_gram_by_arm={}, arm_order=case['arms'])
    journal.update(pairing=pair, prefix_losses=prefix['losses'])
    adapter.references = warm['grams'] if warm else []
    arms, outputs, first = {}, {}, {}
    for name in case['arms']:
        trace_file = name+'_trace.json'
        if warm and name in warm.get('controls', {}):
            output_bytes, x = warm['controls'][name]
            artifacts[name+'.pt'] = store(folder/(name+'.pt'),output_bytes)
            require(artifacts[name+'.pt']==source['outputs'][name], 'Verified control changed')
            trace = warm['traces'][name]
            artifacts[trace_file] = store(folder/trace_file,warm['raw_traces'][name])
            require(artifacts[trace_file]==warm['row']['artifacts'][trace_file], 'Verified trace changed')
            arms[name] = deepcopy(warm['row']['arms'][name])
            pair['suffix_rng_by_arm'][name] = warm['row']['pairing']['suffix_rng_by_arm'][name]
        else:
            verify = adapter.check_suffix(prefix, y)

            def check(*args):
                try:
                    verify(*args)
                except ValueError as exc:
                    if warm:
                        raise reuse.RejectPrefix(str(exc)) from exc
                    raise

            (x, detail), seconds, count = phase(name, lambda op:p0.runtime.run_suffix(
                model, op, y, case, adapter.native_arm(name), prefix, config=adapter.sampler,
                check=check, response_update=adapter.response_update(name)))
            trace, rng = detail['trace'], detail['final_rng']
            if name == 'B':
                work = verify_b(trace, grid, n, count, detail['module_counts'])
                updates = work['updates']
            else:
                updates = adapter.verify_suffix(name, trace, count, meta)
                work = adapter.work[name]
            exit_rng = dict(cpu=p0.tensor_id(rng['cpu']), cuda=list(map(p0.tensor_id, rng['cuda'])))
            if exit_rng != dict(cpu=expected['final_cpu_rng'], cuda=expected['final_cuda_rng']):
                raise reuse.RejectPrefix('Suffix RNG mismatch: '+name)
            pair['suffix_rng_by_arm'][name] = dict(matched=True, **exit_rng)
            require(math.isfinite(detail['loss']), 'Nonfinite terminal loss')
            started = monotonic()
            quality = p0.metrics(x, truth)
            metric_seconds = monotonic()-started
            arms[name] = dict(**quality, physical_rmse=detail['physical_rmse'], counts=count,
                updates=updates, work=work, sigma_hat=case['sigma'], suffix_seconds=seconds,
                seconds=prefix_row['seconds']+seconds, evaluation_seconds=metric_seconds,
                observation_mse=detail['loss'], original_module_counts=detail['module_counts'])
            journal['arms'][name] = arms[name]
            require(x.shape==truth.shape and x.dtype==torch.float32,'Invalid final image')
            artifacts[name+'.pt'] = checked_tensor(folder/(name+'.pt'),x)
            artifacts[trace_file] = save(folder/trace_file,trace)
        first[name] = adapter.first_gram(trace[0])
        outputs[name] = x
        save(record, journal)
    pair['first_gram_by_arm'] = {name:reuse.match(first['B'], first[name], n) for name in ('K0','K1')}
    pair['p0_first_gram'] = adapter.grams
    for arm in arms.values():
        arm.update(pairing_sha256=identity(pair), observation_sha256=meta['y']['sha256'])
    old.check_measurement(case, payload, meta)
    audit = {}
    if diag.probe(case):
        started = monotonic()
        op = operator(model.device)
        with p0.phase_counters(model, op) as count:
            directions = [diag.directions(op, *args) for args in adapter.states]
            sync()
        require(tuple(x['t'] for x in directions) == diag.PROBES and count['forward_attempts']==0,
                'Missing same-state probes or extra NFE')
        cpu = operator('cpu')
        with p0.phase_counters(model, cpu) as offline:
            terminal = diag.terminal(cpu, case['task'], truth, payload, outputs)
        audit = dict(directions=directions, terminal=terminal, direction_counts=count,
                     terminal_counts=offline, seconds=monotonic()-started)
    artifacts.update(gallery_digests(case,truth,payload,outputs))
    old.parent.gallery(folder, case, None, truth, payload, outputs)
    journal.update(phase='complete', status='complete', audit=audit)
    artifacts['run.json'] = save(record, journal)
    return dict(status='complete', observation=meta, prefix=prefix_row, mad=None, pairing=pair,
                source=source, arms=arms, audit=audit,artifacts=artifacts)


class Production(old.Production):
    def preflight(self, prior):
        binding = device.bind(self.gpu)
        require(prior is None or prior.get('device_binding')==binding, 'Resume GPU changed')
        return binding

    def qualify(self, cases):
        from modules.diffusion_model import _precompute_diffusion_params
        from utils.a173.records import read
        binding = self.preflight(None)
        # A173 writes capacity and admission before it has finished qualifying.
        # Stage them on the same filesystem. Only copy validated pointers so
        # capacity continues to count just the pending cases.
        root = self.root
        with TemporaryDirectory(dir=root.parent.parent,prefix='.a174-admit-') as temporary:
            stage = Path(temporary)
            for pointer in (root/'cases').glob('*/completed.json'):
                copy = stage/pointer.relative_to(root)
                copy.parent.mkdir(parents=True)
                copy.write_bytes(pointer.read_bytes())
            try:
                self.root = stage
                cfg = super().qualify(cases)
            finally:
                self.root = root
            self.admission = {name:read(stage/name) for name in ('capacity.json','admission.json')}
        require(self.uuid == cfg['device']['uuid'] == binding['uuid'], 'GPU changed during admission')
        cfg['device_binding'] = binding
        require(old.parent.delivery.git('merge-base', BASE, self.pin) == BASE, 'Missing A173 ancestor')
        self.alpha_clock = p0.tensor_id(_precompute_diffusion_params()['alphas_cumprod'])
        cfg.update(experiment='A174', card_sha256=digest(CARD), parent_pin=BASE,
                   alpha_clock=self.alpha_clock,
                   strategy='B whitened primal CG2 DDPM, w unused; A diagnostics only')
        self.parent = reuse.Parent(cfg)
        return cfg

    def __call__(self, case, folder):
        from modules.diffusion_model import ImageNetDiffusionModel
        from utils.a67_model_freeze import frozen_network

        require(device.framework_uuid()==self.uuid, 'Sampling UUID drift')
        path = self.paths['imagenet_'+case['image_id']]
        require(digest(path) == case['image_sha256'], 'Image changed')
        truth = old.rt.load_truth('zaps', path)
        with precision('LEGACY_IEEE'):
            load_seconds = 0.
            if self.model is None:
                metric = p0.metric_gate(truth)
                require(metric['backbone']['sha256'] == old.BACKBONE and
                        metric['calibration']['sha256'] == old.CALIBRATION, 'Metric assets changed')
                save(folder/'metric_smoke.json', metric)
                ck = self.checkpoints['imagenet']
                require(digest(ck['path']) == ck['sha256'], 'Model changed')
                start = monotonic()
                self.model = ImageNetDiffusionModel(ck['path'], device='cuda:0')
                require(all(p.dtype == torch.float32 for p in self.model.model.parameters()), 'Need FP32')
                require(p0.tensor_id(self.model.alphas_cumprod) == self.alpha_clock, 'Changed VP clock')
                torch.cuda.synchronize()
                load_seconds = monotonic()-start
            kernel = self.kernel if case['task']=='motion_deblur' else None
            torch.cuda.reset_peak_memory_stats()
            monitor = old.rt.a154.confirmed
            with frozen_network(self.model.model), monitor.gpu_samples(self.uuid) as samples:
                try:
                    result = attempt(case, self.model, truth, kernel, folder, self.prepared[case['key']],
                                     self.parent, self.cold_reason)
                finally:
                    save(folder/'load.json', samples)
            result['artifacts']['load.json'] = save(folder/'load.json',
                                                    [dict(s,gpu_uuid=self.uuid) for s in samples])
            result.update(timing_status=monitor.timing_status(samples), model_load_seconds=load_seconds,
                case_peak_bytes=dict(allocated=torch.cuda.max_memory_allocated(),
                                     reserved=torch.cuda.max_memory_reserved()))
            return result


def attempt(case, model, truth, kernel, folder, prepared, parent, force_cold=None):
    from utils.a173.records import read
    try:
        return sample(case, model, truth, kernel, folder, prepared, parent, force_cold)
    except reuse.RejectPrefix as exc:
        exc.warm = read(folder/'run.json')['source']['path'] != 'cold'
        raise
