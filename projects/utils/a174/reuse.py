"""Read only a sealed A173 P0 and the successful attempt recorded in its manifest."""
from hashlib import sha256
import io
import json
import math
import pickle
import re

import torch

from utils.a173 import plan, runtime, sync
from utils.a173.plan import METRICS, digest, identity, require
from utils.a173.records import read
from utils.diag_zaps_sampler_parity import rng_state
from utils.no_learning_replay import noise_from_seed
from .plan import BASE, CLEAR, P0, TREE
from .device import proven

p0 = runtime.p0
DAMAGED = (ValueError, OSError, RuntimeError, KeyError, TypeError, IndexError,
           AttributeError, EOFError, pickle.UnpicklingError, OverflowError)


class RejectPrefix(ValueError):
    """A warm entry disagreed with the restored state. Retain the rejection as a paid attempt."""


def streams(case, device, shape):
    initial, _, before = noise_from_seed(case['seed'], device, shape=shape)
    after = rng_state(device)
    return dict(initial_noise=p0.tensor_id(initial), entry_cpu_rng=p0.tensor_id(before['cpu']),
        entry_cuda_rng=list(map(p0.tensor_id, before['cuda'])), final_cpu_rng=p0.tensor_id(after['cpu']),
        final_cuda_rng=list(map(p0.tensor_id, after['cuda'])))


def check_entry(prefix, sampler, grid, expected):
    entry, opt = prefix['entry'], prefix['optimizer']
    size = sampler['img_size']
    actual = dict(initial_noise=p0.tensor_id(entry['initial']), entry_cpu_rng=p0.tensor_id(entry['cpu_rng']),
                  entry_cuda_rng=list(map(p0.tensor_id, entry['cuda_rng'])))
    require(all(actual[k] == expected[k] for k in actual), 'Prefix initial or entry RNG mismatch')
    require(entry['tau'].tolist() == grid[::-1] and prefix['nfe_counter'] == 270 and
            len(prefix['losses']) == 9 and all(math.isfinite(x) for x in prefix['losses']), 'Bad prefix clock')
    group, = opt['param_groups']
    require(group['params'] == [0,1] and group['lr'] == sampler['lr'] and
            group['betas'] == (.9,.999) and group['eps'] == 1e-8 and
            group['weight_decay'] == 0 and not group['amsgrad'] and not group.get('maximize') and
            not group.get('differentiable') and not group.get('capturable') and set(opt['state']) == {0,1},
            'Unexpected Adam recipe')
    for i, (key, shape) in enumerate([('zeta',(30,)), ('D',(30,3,size,size))]):
        state = opt['state'][i]
        require(set(state) == {'exp_avg','exp_avg_sq','step'} and float(state['step']) == 9 and
                state['exp_avg_sq'].min() >= 0, 'Invalid Adam step or second moment')
        for value in (entry[key], state['exp_avg'], state['exp_avg_sq']):
            require(value.shape == shape and value.dtype == torch.float32 and torch.isfinite(value).all(),
                    'Invalid prefix parameter or moment')
    require(entry['zeta'].min() >= 1e-6, 'Invalid prefix zeta')


def match(first, second, n):
    # A173 normalizes an unresolved Gram to a five-field descriptor.
    # Restore the zero variance field used by the A161 comparator.
    if not first['resolved']:
        first = dict(first, signal_variance=0.)
    if not second['resolved']:
        second = dict(second, signal_variance=0.)
    report = p0.sr_first_gram_pair(first, second, n)
    if report['status'] != 'passed':
        raise RejectPrefix('FP32 first Gram mismatch: '+str(report))
    return report


def verified_bytes(folder, name, expected):
    path = folder/name
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe '+name)
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, 'Damaged '+name)
    return data


def tensor(data):
    return torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)


class Parent:
    def __init__(self, config, root=P0):
        self.root, self.config, self.error = root, config, None
        try:
            require(root.is_dir() and not root.is_symlink(), 'P0 absent or unsafe')
            require(read(root/'identity.json') == dict(pin=BASE, batch='P0', card_sha256=digest(plan.CARD)),
                    'Parent identity mismatch')
            manifest = sync.verified(root, 'P0', BASE)
            self.seal = manifest['manifest.json']
            pub = root/'publish'
            self.rows = json.loads(verified_bytes(pub, 'records.json', manifest['records.json']))
            prior = self.prior = json.loads(verified_bytes(pub, 'resolved_config.json', manifest['resolved_config.json']))
            require(prior['code']['tree'] == TREE and prior['code']['commit'] == BASE, 'Wrong A173 tree')
            for key in ('manifest_sha256','metrics','versions','precision','history_sha256',
                        'blur_policy_sha256','motion_sha256','sr'):
                require(config[key] == prior[key], 'P0 protocol differs: '+key)
            require(config['kernel']['sha256'] == prior['kernel']['sha256'] and
                    config['checkpoints']['imagenet']['sha256'] == prior['checkpoints']['imagenet']['sha256'],
                    'Wrong kernel or checkpoint')
            def libraries(source):
                return {k:v['sha256'] for k,v in source['model_library'].items()}
            require(libraries(config) == libraries(prior), 'Wrong network implementation')
        except DAMAGED as exc:
            self.error = str(exc)

    def select(self, case, payload, meta, expected, adapter):
        info = dict(source=str(self.root), pin=BASE, path='cold', reason=self.error,
                    manifest=getattr(self, 'seal', None), clock_ok=True)
        if self.error is not None:
            return info, None
        try:
            data = self._prefix(case, payload, meta, expected, adapter)
        except DAMAGED as exc:
            info['reason'] = str(exc)
            return info, None
        row, source = data['row'], data['folder']
        info.update(path='prefix', attempt=row['attempt'], prefix_sha256=row['artifacts']['prefix.pt'],
                    clock_ok=False, previous_timing=row['timing_status'])
        try:
            load = json.loads(verified_bytes(source, 'load.json', row['artifacts']['load.json']))
            require(proven(self.prior) and proven(self.config),
                    'Missing verified framework UUID for P0 or current clock')
            require(self.prior['device'] == self.config['device'] and
                    all(s['gpu_uuid']==self.prior['device_binding']['uuid'] for s in load) and
                    runtime.rt.a154.confirmed.timing_status(load) == row['timing_status'] == CLEAR,
                    'P0 timing shared, unknown or different device')
            journal = json.loads(verified_bytes(source, 'run.json', row['artifacts']['run.json']))
            require(journal['status'] == 'complete' and journal['case'] == row['case'] and
                    journal['pairing'] == row['pairing'] and
                    journal['prefix_seconds'] == row['prefix']['seconds'] and
                    journal['counts']['prefix'] == row['prefix']['counts'], 'P0 prefix clock mismatch')
            info['clock_ok'] = True
            controls = {}
            for name in ('K0','K1'):
                require(name in data['traces'], 'Missing verified '+name+' trace')
                prior, saved = journal['arms'][name], row['arms'][name]
                require(prior['suffix_seconds'] == saved['suffix_seconds'] > 0 and
                        prior['method_equivalent_seconds'] == saved['seconds'] and
                        journal['counts'][name] == saved['counts'] and
                        all(prior['metrics'][k]==saved[k] for k in (*METRICS,'physical_rmse')),
                        'Invalid P0 control metrics or clock: '+name)
                output = verified_bytes(source, name+'.pt', row['artifacts'][name+'.pt'])
                x = tensor(output)
                require(x.shape == data['prefix']['entry']['initial'].shape and
                        x.dtype == torch.float32 and torch.isfinite(x).all(), 'Bad '+name+' output')
                controls[name] = (output, x)
            data['controls'] = controls
            info.update(path='controls', reason='verified P0 controls and prefix',
                        outputs={k:row['artifacts'][k+'.pt'] for k in controls})
        except DAMAGED as exc:
            info['reason'] = str(exc)
        if case['task']=='motion_deblur' and not info['clock_ok']:
            info.update(path='cold',clock_ok=True,previous_clock_ok=False,
                        reason='Motion requires a comparable prefix clock, same-seed cold restart: '+
                               info['reason'])
            return info,None
        return info, data

    def _prefix(self, c, payload, meta, expected, adapter):
        key, cell, image = c['key'], c['cell'], 'imagenet_'+c['image_id']
        row = self.rows[key]
        require(self.prior['controllers'][cell] == self.config['controllers'][cell] and
                self.prior['controllers'][cell] == dict(grid=adapter.grid, sampler=adapter.sampler),
                'Sampler or clock mismatch')
        for k in ('tensor','sha256'):
            require(self.config['assets'][image][k] == self.prior['assets'][image][k], 'Parent input mismatch')
        require(dict(row['case'], arms=c['arms']) == c and
                {k:v for k,v in row['observation'].items() if k != 'streams'} == meta and
                self.prior['measurements'][key] == identity(meta), 'P0 observation or image changed')
        attempt = row['attempt']
        require(re.fullmatch('attempt-[A-Za-z0-9_-]+', attempt), 'Bad attempt pointer')
        directory = self.root/'cases'/key
        folder = directory/attempt
        require(folder.resolve() == folder and directory.resolve() == directory, 'Unsafe attempt')
        marker = read(directory/'completed.json')
        require(marker['attempt'] == attempt and
                json.loads(verified_bytes(folder, 'paired.json', marker['sha256'])) == row,
                'Unsealed successful attempt')
        art, pair = row['artifacts'], row['pairing']
        previous = tensor(verified_bytes(folder, 'observation.pt', art['observation.pt']))
        require(previous.keys() == payload.keys() and all(
            (previous[k] is None if x is None else p0.tensor_id(previous[k]) == p0.tensor_id(x))
            for k,x in payload.items()), 'Saved observation differs')
        require(pair['prefix_artifact'] == art['prefix.pt'] and
                all(pair[k] == v for k,v in expected.items()), 'Parent initial, prefix or RNG differs')
        raw = verified_bytes(folder, 'prefix.pt', art['prefix.pt'])
        prefix = tensor(raw)
        check_entry(prefix, adapter.sampler, adapter.grid, expected)
        require(runtime.independent(prefix['entry']['initial'], payload['standard_noise']) ==
                row['observation']['streams'], 'P0 random stream mismatch')
        sr = c['task'] == 'super_resolution'
        p0.validate_counts(row['prefix']['counts'], 270, 9, adapter.grid, sr)
        traces,raw_traces = {},{}
        for name in ('K0','K1'):
            rng = pair['suffix_rng_by_arm'][name]
            require(rng['matched'] and rng['cpu'] == expected['final_cpu_rng'] and
                    rng['cuda'] == expected['final_cuda_rng'], 'Broken P0 exit RNG')
            p0.validate_counts(row['arms'][name]['counts'], 30, 1, adapter.grid, sr)
            path = name+'_trace.json'
            try:
                raw_trace = verified_bytes(folder,path,art[path])
                trace = json.loads(raw_trace)
                adapter.verify_suffix(name, trace, row['arms'][name]['counts'], meta)
                traces[name] = trace
                raw_traces[name] = raw_trace
            except DAMAGED:
                continue
        require(traces, 'No verified P0 first Gram')
        grams = [adapter.first_gram(trace[0]) for trace in traces.values()]
        if len(grams) == 2:
            match(*grams, meta['effective_measurements'])
        return dict(row=row, folder=folder, prefix=prefix, raw=raw, traces=traces,
                    raw_traces=raw_traces, grams=grams)
