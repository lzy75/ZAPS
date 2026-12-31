"""Immutable six-case admission and read-only access to successful A174 attempts."""
import json
from pathlib import Path
import re

import torch

from utils.a173 import records, runtime
from utils.a173.plan import digest, identity, require, PROJECTS
from utils.a174 import guard, plan, reuse, device

PIN = '0f679cb547302a8231c6c62425115ae60c1eb444'
RESULT = '27a689e594f682a2d29dd6c5053ef94b4daf9914'
RUN = '20261231T031232Z-3hwFFHd0'
PARENT = Path('/data0/lzy/ZAPS-results/diag_a174_cond_gaussian')/RUN/(RUN+'-screen')
CARD = PROJECTS/'experiment_cards/A175_sr_mechanism_v1.md'
ARCHIVE = Path(__file__).with_name('archive_v1.json')
ERRORS = reuse.DAMAGED + (TypeError, IndexError, UnicodeError, OverflowError)
read = records.read
p0 = runtime.p0


def cases():
    return [c for c in plan.matrix() if c['image_id'] in ('00000','00001','00009')]


def archive():
    require(digest(ARCHIVE)=='3cecc31afccc37cace76f2bb5d622216cdda1a4d9d64559a2e469c70ed27d30a',
            'Archived anchors changed')
    a = read(ARCHIVE)
    require(a['pin']==PIN and a['result']==RESULT and a['run']==RUN and
            set(a['cases'])=={c['key'] for c in cases()} and len(cases())==6 and
            digest(plan.CARD)==a['common']['card_sha256'], 'Frozen panel or card changed')
    return a


def qualify(cfg, common):
    # Paths may move. Model, library and kernel *bytes* may not.
    for k in ('alpha_clock','precision','metrics','controllers','history_sha256','manifest_sha256',
              'blur_policy_sha256','versions'):
        require(identity(cfg[k])==identity(common[k]), 'A174 environment mismatch: '+k)
    for k in ('checkpoints','model_library'):
        require({n:v['sha256'] for n,v in cfg[k].items()}=={n:v['sha256'] for n,v in common[k].items()},
                'A174 asset mismatch: '+k)
    require(cfg['kernel']['sha256']==common['kernel']['sha256'],'Motion kernel mismatch')


def check_case(case, anchor, meta, truth, payload, seal):
    runtime.check_measurement(case,payload,meta)
    require(identity(meta)==seal and runtime.TENSOR(truth)['sha256']==meta['truth_sha256'] and
            meta['mask'] is None and case['sigma']==.05 and payload['mask'] is None,
            'Changed preflight')
    actual = dict(image_sha256=case['image_sha256'],input_tensor_sha256=meta['truth_sha256'],
        measurement_seed=case['measurement_seed'],seed=case['seed'],sigma=case['sigma'],
        order=','.join(case['arms']),observation_sha256=meta['y']['sha256'],
        standard_noise_sha256=meta['standard_noise']['sha256'],effective_M=meta['effective_measurements'],
        blur_kernel_sha256=meta.get('kernel_sha256') or '',measurement_protocol=case['measurement_protocol'],
        generation_device=meta['generation_device'])
    for k,v in actual.items():
        require(str(v)==anchor[k],'A174 fixed case mismatch: '+k)


def load(folder,name,sha):
    guard.regular(folder/name)
    return reuse.verified_bytes(folder,name,sha)


class Parent:
    def __init__(self, root, fixed):
        self.root, self.fixed = root, fixed
        self.error = None
        try:
            guard.directory(root)
            pub = root/'publish'
            guard.directory(pub)
            for name in ('identity.json','status.json','resolved_config.json'):
                guard.regular(root/name)
            status = read(root/'status.json')
            require(status['status']=='complete' and status['protocol']==fixed['protocol'],
                    'Unsealed parent or wrong protocol')
            manifest = json.loads(load(pub,'manifest.json',status['manifest']))
            def sealed(k):
                return load(pub,k,manifest[k])
            for file,sha in fixed['files'].items():
                require(manifest[file]==sha,'Wrong A174 archive: '+file)
                sealed(file)
            cfg = self.cfg = json.loads(sealed('resolved_config.json'))
            require(identity(cfg)==fixed['protocol'] and cfg==read(root/'resolved_config.json')
                    and cfg['code']['commit']==PIN and cfg['cases']==plan.matrix() and device.proven(cfg)
                    and all(cfg[k]==v for k,v in fixed['common'].items()), 'Wrong A174 config')
            require(sealed('card.md')==plan.CARD.read_bytes() and
                    read(root/'identity.json')==guard.identity(root,PIN,cfg['device_binding']['requested'],
                                                             digest(plan.CARD)), 'Wrong A174 identity')
            self.rows = json.loads(sealed('records.json'))
            self.manifest = status['manifest']
        except ERRORS as exc:
            self.error = repr(exc)

    def select(self, case, adapter, payload, expected, meta):
        source = dict(parent=str(self.root),path='cold',observation='regenerated',reasons=[])
        if self.error:
            source['reasons'].append(self.error)
            return source,None
        try:
            return source,self._select(case,adapter,payload,expected,meta,source)
        except ERRORS as exc:
            source.update(path='cold',observation='regenerated')
            source['reasons'].append(repr(exc))
            return source,None

    def _select(self,c,adapter,payload,expected,meta,source):
        key = c['key']
        anchor = self.fixed['cases'][key]
        row = self.rows[key]
        records.validate(row,c,self.fixed['protocol'])
        attempt = row['attempt']
        require(re.fullmatch(r'attempt-[A-Za-z0-9_-]+',attempt),'Bad attempt')
        d = self.root/'cases'/key
        folder = d/attempt
        guard.directory(d)
        guard.directory(folder)
        guard.regular(d/'completed.json')
        marker = read(d/'completed.json')
        require(marker['attempt']==attempt and json.loads(load(folder,'paired.json',marker['sha256']))==row,
                'Wrong successful record')
        obs = row['observation']
        # Re-evaluated CPU gate roundoff is not the observation. Check the
        # sealed metadata against the protocol and compare actual tensor bytes.
        require(identity({k:v for k,v in obs.items() if k!='streams'})==self.cfg['measurements'][key]
                and all(identity(obs[k])==identity(v) for k,v in meta.items() if k!='gate'),
                'Parent observation mismatch')
        pair,art = row['pairing'],row['artifacts']
        require(identity(pair)==anchor['pairing_sha256'] and pair['adam_verified'] and
                pair['arm_order']==c['arms'] and all(pair[k]==v for k,v in expected.items()) and
                pair['prefix_artifact']==art['prefix.pt']==anchor['prefix_sha256'],'Wrong pair or stream')
        require(self.cfg['controllers'][c['cell']]==dict(grid=adapter.grid,sampler=adapter.sampler),
                'Changed time grid or sampler')
        prefix = reuse.tensor(load(folder,'prefix.pt',art['prefix.pt']))
        reuse.check_entry(prefix,adapter.sampler,adapter.grid,expected)
        require(runtime.independent(prefix['entry']['initial'],payload['standard_noise'])==obs['streams'],
                'Paired streams changed')
        sr = c['task']=='super_resolution'
        p0.validate_counts(row['prefix']['counts'],270,9,adapter.grid,sr)
        source.update(path='prefix',attempt=attempt,manifest=self.manifest,prefix_sha256=art['prefix.pt'])
        try:
            saved = reuse.tensor(load(folder,'observation.pt',art['observation.pt']))
            require(saved.keys()==payload.keys() and all(
                saved[k] is None if x is None else p0.tensor_id(saved[k])==p0.tensor_id(x)
                for k,x in payload.items()), 'Original payload mismatch')
            payload = saved
            source['observation'] = 'original'
        except ERRORS as exc:
            source['reasons'].append('observation: '+repr(exc))
        outputs,grams = {},{}
        for name in c['arms']:
            arm = row['arms'][name]
            require(pair['suffix_rng_by_arm'][name]==dict(cpu=expected['final_cpu_rng'],
                    cuda=expected['final_cuda_rng'],matched=True),'Parent exit RNG mismatch')
            p0.validate_counts(arm['counts'],30,1,adapter.grid,sr)
            require(all(arm[k]==v for k,v in anchor['metrics'][name].items()),'Parent CSV drift')
            try:
                path = name+'_trace.json'
                trace = json.loads(load(folder,path,art[path]))
                if name!='B':
                    adapter.verify_suffix(name,trace,arm['counts'],obs)
                else:
                    from utils.a174.sampling import verify_b
                    verify_b(trace,adapter.grid,adapter.dimension,arm['counts'],arm['original_module_counts'])
                grams[name] = adapter.first_gram(trace[0])
                path = name+'.pt'
                x = reuse.tensor(load(folder,path,art[path]))
                require(x.shape==prefix['entry']['initial'].shape and x.dtype==torch.float32 and
                        torch.isfinite(x).all(), 'Invalid endpoint')
                outputs[name] = x
            except ERRORS as exc:
                source['reasons'].append(name+': '+repr(exc))
        if 'B' in grams:
            for name in ('K0','K1'):
                if name in grams:
                    require(reuse.match(grams['B'],grams[name],adapter.dimension)==pair['first_gram_by_arm'][name],
                            'Archived Gram descriptor mismatch')
        source['cached'] = sorted(outputs)
        return dict(prefix=prefix,payload=payload,outputs=outputs,grams=grams)
