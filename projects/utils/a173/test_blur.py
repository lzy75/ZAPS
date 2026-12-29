"""Device-specific A114 evidence never supplies an A173 ImageNet blur payload."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from utils.test_a161_imagenet import SyntheticScore
from . import archive, plan, runtime, link, records


def blur_cases(batch):
    return [c for c in plan.matrix(batch) if c['measurement_protocol'] == plan.BLUR_PROTOCOL]


class Blur(TestCase):
    def test_scope_and_source_counts(self):
        all_cases = [c for b in plan.BATCHES for c in plan.matrix(b)]
        history = {k:v for k,v in archive.historical(all_cases).items() if v}
        audit = archive.POLICY['audit_only']
        strict = {k:v for k,v in history.items() if k not in audit}
        self.assertEqual((len(history),len({v[1] for v in history.values()})),(200,160))
        self.assertEqual((len(strict),len({v[1] for v in strict.values()})),(180,140))
        self.assertEqual([sum(c['key'] in strict for c in plan.matrix(b))
                          for b in plan.BATCHES], [100,40,40,0,40])
        self.assertEqual(len(audit),20)
        for c in blur_cases('P0'):
            key = c['key']
            self.assertEqual(key in audit, int(c['image_id']) < 10)
            record = archive.compare(c, {}, history.get(key))
            self.assertEqual(record['status'],'audit_only' if key in audit else 'new')
            if key in audit:
                self.assertEqual(record['historical_device'],'cuda:0')
                self.assertEqual(record['lines'],audit[key])
        self.assertTrue(all(k in strict for k,v in history.items()
                            if 'G' in v[2] and 'inpainting' in k))
        for key in strict:
            case = next(c for c in all_cases if c['key']==key)
            with self.assertRaisesRegex(ValueError,'expected=.*actual='):
                archive.compare(case, {'y':torch.zeros(1)}, strict[key])

    def test_protocol_and_bad_input_before_score(self):
        x = torch.zeros((1,3,256,256))
        model = SyntheticScore()
        case = blur_cases('P0')[0]
        for change in [dict(measurement_protocol='A114'),dict(sigma=.1),dict(measurement_seed=1),
                       dict(seed=401000),dict(frozen_y_archive={'path':'old/y.pt'})]:
            with self.subTest(change=change), TemporaryDirectory() as tmp, \
                 patch.object(runtime.p0,'sample_case') as sampling:
                with self.assertRaises(ValueError):
                    runtime.sample(dict(case,**change), model, None, x, None, None, Path(tmp))
                sampling.assert_not_called()
                self.assertEqual(records.read(Path(tmp)/'observed.json')['forward_attempts'],0)

    def test_two_complete_panels_and_resume(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(4)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            engine = runtime.Production(root,'fixture','cpu')
            engine.kernel = original_motion_kernel(0)
            buf = BytesIO()
            np.save(buf,engine.kernel,allow_pickle=False)
            self.assertEqual(sha256(buf.getvalue()).hexdigest(),plan.KERNEL_SHA)
            assets, baseline = {}, {}
            for i in range(20):
                name = f'imagenet_{i:05}'
                path = root/(name+'.png')
                pixels = np.random.default_rng(i).integers(0,256,(256,256,3),dtype=np.uint8)
                Image.fromarray(pixels).save(path)
                engine.paths[name] = str(path)
                assets[name] = dict(tensor=runtime.TENSOR(runtime.rt.load_truth('zaps',path)))
            cfg = dict(assets=assets)
            for batch in ('P0','P3'):
                cases = blur_cases(batch)
                self.assertEqual(Counter(c['task'] for c in cases),dict(gaussian_deblur=20,motion_deblur=20))
                cases = [dict(c,image_sha256=plan.digest(engine.paths['imagenet_'+c['image_id']])) for c in cases]
                engine.references = archive.historical(cases)
                parent = None if batch=='P0' else ({},{},baseline)
                seals = engine.prepare(cases,cfg,parent,{},device='cpu')
                self.assertEqual(len(seals),40)
                for c in cases:
                    key = c['key']
                    payload, meta, seal = engine.prepared[key]
                    self.assertEqual(meta['generation_device'],'cpu')
                    self.assertEqual(seals[key],seal)
                    self.assertEqual(meta['historical_y']['status'],
                                     'audit_only' if int(c['image_id']) < 10 else 'new')
                    gen = torch.Generator(device='cpu').manual_seed(c['measurement_seed'])
                    eps = torch.randn((1,3,256,256),device='cpu',generator=gen)
                    self.assertTrue(torch.equal(payload['y'],payload['mean']+.05*eps))
                    if parent:
                        self.assertEqual(meta,baseline[key]['observation'])
                    else:
                        baseline[key] = dict(observation=deepcopy(meta))
                    # Reach the actual A161 sampler boundary with the sealed payload.
                    x = runtime.rt.load_truth('zaps',engine.paths['imagenet_'+c['image_id']])
                    k = engine.kernel if c['task']=='motion_deblur' else None
                    with patch.object(runtime.p0,'sample_case',side_effect=StopIteration) as entry, \
                         patch.object(runtime,'observe',side_effect=AssertionError('regenerated y')):
                        with self.assertRaises(StopIteration):
                            runtime.sample(c,SyntheticScore(),None,x,k,None,root,controls=(
                                [baseline[key]] if parent else []),prepared=engine.prepared[key])
                        self.assertIs(entry.call_args.args[3],payload)
                    if c['image_id']=='00004':
                        # Also exercise the real A161 prefix through the first score call.
                        score = SyntheticScore()
                        score.sqrt_alphas_cumprod = score.alphas_cumprod.sqrt()
                        score.sqrt_one_minus_alphas_cumprod = (1-score.alphas_cumprod).sqrt()
                        initial = torch.randn(x.shape,generator=torch.Generator().manual_seed(c['seed']))
                        baseline[key]['pairing'] = dict(initial_noise=runtime.p0.tensor_id(initial))
                        def reached(_model, inputs):
                            raise RuntimeError('first score reached')
                        with score.model.register_forward_pre_hook(reached), \
                             self.assertRaisesRegex(RuntimeError,'first score reached'):
                            runtime.sample(c,score,None,x,k,None,root,
                                controls=[baseline[key]] if parent else [],
                                prepared=deepcopy(engine.prepared[key]))
                        self.assertEqual(records.read(root/'observed.json')['forward_attempts'],1)
                        payload['y'][0,0,0,0] += .1
                        with self.assertRaisesRegex(ValueError,'measurement changed'):
                            runtime.sample(c,SyntheticScore(),None,x,k,None,root,prepared=engine.prepared[key])
                        self.assertEqual(records.read(root/'observed.json')['forward_attempts'],0)
            # The sealed subset does not generate a second observation on resume.
            with patch.object(runtime,'observe',side_effect=AssertionError('replayed completed case')):
                self.assertEqual(engine.prepare(cases,dict(cfg,measurements=seals),parent,baseline),seals)
            broken = deepcopy(baseline)
            broken[cases[-1]['key']]['observation']['y']['sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError,'Measurement drift'):
                engine.prepare(cases,dict(cfg,measurements=seals),parent,broken)
            with self.assertRaisesRegex(ValueError,'observation drift'):
                link.measurement(cases[-1],broken[cases[-1]['key']]['observation'],
                                 baseline[cases[-1]['key']]['observation'])

    def test_wrong_required_y_in_last_case_stops_batch_before_first_forward(self):
        # The first two have no frozen y. The third must match a real G/J inpainting digest.
        cases = [*blur_cases('P0')[-2:], list(plan.matrix('P0'))[120]]
        root_context = TemporaryDirectory()
        self.addCleanup(root_context.cleanup)
        root = Path(root_context.name)
        x = torch.ones((1,3,16,16))
        images = {'imagenet_'+c['image_id']:dict(tensor=runtime.TENSOR(x)) for c in cases}
        engine = runtime.Production(root,'fixture','cpu')
        engine.kernel = None
        engine.paths = {k:k for k in images}
        engine.references = archive.historical(cases)
        entered = []
        def observed(c,truth,device,kernel):
            entered.append(c['key'])
            payload = dict(y=x,mask=None,standard_noise=x)
            meta = dict(y=runtime.TENSOR(x),mask=None,standard_noise=runtime.TENSOR(x),
                        generation_device='cpu', **{k:c[k] for k in ('key','measurement_protocol',
                        'image_sha256','seed','measurement_seed','sigma')})
            return None,payload,meta
        with patch.object(records,'matrix',return_value=cases), \
             patch.object(engine,'qualify',return_value=dict(assets=images)), \
             patch.object(runtime.rt,'load_truth',return_value=x), \
             patch.object(runtime,'observe',side_effect=observed), \
             patch.object(runtime.p0,'metric_gate') as smoke, patch.object(runtime,'sample') as sample:
            with self.assertRaisesRegex(ValueError,'Historical y mismatch'):
                records.run(root,'P0',engine)
            self.assertEqual(entered,[c['key'] for c in cases])
            sample.assert_not_called()
            smoke.assert_not_called()
            failure = records.read(root/'status.json')
            self.assertEqual(failure['completed'],0)
            for text in (cases[-1]['key'], 'device=cpu','raw','expected=', 'actual=', "'J'"):
                self.assertIn(text, failure['error'])
            self.assertFalse((root/'resolved_config.json').exists())
            self.assertFalse((root/'cases').exists())
        with self.assertRaisesRegex(ValueError,'Missing mandatory'):
            archive.compare(cases[-1],{'y':x},None)
