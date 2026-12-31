"""CPU-only protocol tests. Real A174 operators, suffixes, counters, Adam and noise."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

from utils.a173 import runtime as old
from utils.a173.plan import digest, identity
from utils.a174 import plan, guard, reuse, sampling, solver, report
from utils.a174.test_paths import Fixture, prepared, tiny, SAMPLE
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from . import evidence as ev, physics, probes, study


def metrics(z,x):
    return dict(psnr=23.,ssim=.7,lpips=.25,raw_mse=float((z.double()-x.double()).square().mean()))


def parent_fixture(base, case, x, net, kernel, data):
    root = base/'fixture0'/'fixture0-screen'
    key,attempt = case['key'],'attempt-valid'
    d = root/'cases'/key/attempt
    d.mkdir(parents=True)
    row = sampling.attempt(case,net,x,kernel,d,data,reuse.Parent({},base/'absent'),None)
    row['artifacts']['load.json'] = guard.save(d/'load.json',SAMPLE)
    cfg = dict(code=dict(commit=ev.PIN),cases=plan.matrix(),device=dict(uuid='cpu'),
        device_binding=dict(logical=0,index='1',requested='1',uuid='cpu'),
        controllers={case['cell']:dict(grid=old.protocol.grid()[::-1],sampler=old.sampler(case))},
        measurements={key:data[2]})
    protocol = identity(cfg)
    row.update(protocol=protocol,attempt=attempt,case=case,timing_status=plan.CLEAR)
    sha = guard.save(d/'paired.json',row)
    guard.save(d.parent/'completed.json',dict(attempt=attempt,sha256=sha))
    (d.parent/'attempt-latest-failed').mkdir()
    pub = root/'publish'
    pub.mkdir()
    files = {name:guard.save(pub/name,{'fixture':True}) for name in
             ('SUMMARY.txt','statistics.json','paired_per_image.csv')}
    manifest = dict(files,**{'resolved_config.json':guard.save(pub/'resolved_config.json',cfg),
        'records.json':guard.save(pub/'records.json',{key:row}),
        'card.md':guard.store(pub/'card.md',plan.CARD.read_bytes())})
    seal = guard.save(pub/'manifest.json',manifest)
    guard.save(root/'resolved_config.json',cfg)
    guard.save(root/'status.json',dict(status='complete',protocol=protocol,manifest=seal))
    guard.save(root/'identity.json',guard.identity(root,ev.PIN,'1',digest(plan.CARD)))
    fields = report.flatten(row)
    anchor = {k:str(v) if v is not None else '' for k,v in fields.items()}
    anchor['metrics'] = {a:{m:row['arms'][a][m] for m in report.QUALITY} for a in case['arms']}
    fixed = dict(cases={key:anchor},protocol=protocol,files=files,common={})
    return root,fixed,d


class EndToEnd(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.object(old,'sampler',tiny))
        stack.enter_context(patch.object(old.p0,'metrics',metrics))
        cls.home = Path(stack.enter_context(TemporaryDirectory())).resolve()
        engine = Fixture(cls.home)
        cls.x,cls.net = engine.x,engine.net
        cls.c = ev.cases()[0]
        cls.data = prepared(cls.c,cls.x,None)
        cls.root,cls.fixed,cls.d = parent_fixture(cls.home,cls.c,cls.x,cls.net,None,cls.data)

    def run_case(self,root=None,case=None,data=None,fixed=None,kernel=None):
        parent = ev.Parent(root or self.root, fixed or self.fixed)
        return study.analyze(case or self.c,self.net,self.x,kernel,data or self.data,parent,{})

    def test_cache(self):
        hashes = {p:digest(p) for p in self.root.rglob('*') if p.is_file()}
        row = self.run_case()
        self.assertEqual(hashes,{p:digest(p) for p in hashes})
        self.assertEqual(row['ledger']['source']['cached'],['B','K0','K1'])
        self.assertTrue(row['ledger']['B_replay']['bitwise'])
        self.check_row(row,30)

    def check_row(self,row,cost):
        work = row['ledger']['total']
        self.assertEqual((work['forwards'],work['optimizer_backward_completed']),(cost+9,cost//30))
        self.assertEqual(work['input_vjp_attempts']+work['input_jvp_attempts'],0)
        self.assertEqual([p['s'] for p in row['probes']],[916,482,0,-1])
        self.assertEqual(row['probes'][-1]['direct'],row['probes'][-1]['after_readout'])
        self.assertEqual(len(row['terminal']['paired']),3)
        for point in row['probes']:
            self.assertTrue(point['reference']['qualified'],point['reference'])
            self.assertLessEqual(point['reference']['normal_relative'],physics.TOL)
            for stage in ('direct','after_readout'):
                d = point[stage]
                self.assertEqual(len(d['paired']),3)
                for pair,values in d['paired'].items():
                    a,b = pair.split('-')
                    for k,v in values.items():
                        self.assertEqual(v,d['absolute'][a][k]-d['absolute'][b][k])

    def test_motion_and_cold(self):
        c = ev.cases()[3]
        k = original_motion_kernel(0)
        data = prepared(c,self.x,k)
        r,a,d = parent_fixture(self.home/'motion',c,self.x,self.net,k,data)
        warm = self.run_case(r,c,data,a,k)
        self.check_row(warm,30)
        cold = self.run_case(r/'absent',c,data,a,k)
        self.check_row(cold,360)
        self.assertEqual(cold['ledger']['endpoints'],warm['ledger']['endpoints'])
        for name,q in warm['terminal']['absolute'].items():
            self.assertIn('periodic_weak_mse',q)
            self.assertNotIn('null_mse',q)
        self.assertEqual(warm['probes'][0]['state']['innovation'],cold['probes'][0]['state']['innovation'])

    def test_missing_control_and_bad_prefix(self):
        for files,cost in [(['K0.pt','observation.pt'],60),(['K0.pt','K1_trace.json'],90),
                           (['prefix.pt'],360),(['paired.json'],360)]:
            with self.subTest(files=files),ExitStack() as stack:
                for f in files:
                    p = self.d/f
                    stack.callback(p.write_bytes,p.read_bytes())
                    p.write_bytes(b'corrupt')
                result = self.run_case()
                self.check_row(result,cost)
                self.assertTrue(result['ledger']['source']['reasons'])

    def test_wrong_anchors_and_mutated_rhs(self):
        for k in ('standard_noise_sha256','initial_stream','observation_sha256','seed'):
            fixed = deepcopy(self.fixed)
            fixed['cases'][self.c['key']][k] = 'invalid'
            with self.assertRaises(ValueError):
                self.run_case(fixed=fixed)
        data = deepcopy(self.data)
        data[0]['y'].add_(.02)
        with self.assertRaises(ValueError):
            self.run_case(data=data)

    def test_rejected_gram_metered_before_cold_restart(self):
        original = ev.Parent.select
        def altered(parent,*a):
            src,cache = original(parent,*a)
            cache['grams']['K0']['gamma'] += 1.
            return src,cache
        with patch.object(ev.Parent,'select',altered):
            row = self.run_case()
        self.assertEqual(row['ledger']['source']['path'],'cold')
        self.assertEqual(row['ledger']['total']['rejected_F'],1)
        self.assertEqual(row['ledger']['total']['forwards'],370)

    def test_unqualified_reference_skips_only_reference(self):
        original = probes.reference
        with patch.object(probes,'reference',side_effect=lambda *args:original(*args,limit=0)):
            row = self.run_case()
        self.assertEqual(row['ledger']['total']['readout_F'],6)
        for p in row['probes']:
            self.assertFalse(p['reference']['qualified'])
            self.assertIn('reason',p['reference'])
            for stage in ('direct','after_readout'):
                self.assertEqual(set(p[stage]['paired']),{'CG2-none'})

    def test_six_real_suffixes_and_export(self):
        from . import output
        import csv,io
        rows = []
        kernel = original_motion_kernel(0)
        for c in ev.cases():
            k = kernel if c['task']=='motion_deblur' else None
            # At 32² the SR control has only 192 measurements and fails
            # the unchanged 4% noise-RMS gate for seeds 1001 and 1009.
            size = 96 if k is None else 32
            x = torch.linspace(-.5,.5,3*size*size).reshape(1,3,size,size)
            data = prepared(c,x,k)
            with patch.object(old,'sampler',lambda case:old.p0.config(case['task'],size=size)):
                r,a,d = parent_fixture(self.home/('six-'+c['key']),c,x,self.net,k,data)
                row = study.analyze(c,self.net,x,k,data,ev.Parent(r,a),{})
            self.check_row(row,30)
            rows.append(dict(row,wall_seconds=1.))
        files = output.summarize(rows,'a'*40,6.)
        stats = json.loads(files['statistics.json'])
        self.assertEqual(stats['observed']['forwards'],234)
        self.assertEqual(stats['qualified_references'],24)
        self.assertEqual(len(stats['rows']),6)
        table = list(csv.DictReader(io.StringIO(files['paired_per_image.csv'].decode())))
        self.assertEqual(len(table),6*(6+4*2*6))
        self.assertEqual(len([r for r in table if r['image_id']=='00009']),108)
        with self.assertRaises(ValueError):
            output.summarize(rows[:-1],'a'*40,6.)



class Reference(TestCase):
    def test_dense_oracle_and_refusal(self):
        a = torch.randn((9,6),generator=torch.Generator().manual_seed(155))
        r = torch.linspace(-.8,.2,9)
        w = torch.linspace(.2,1.,6)
        wave = NS(analysis=lambda x:x,synthesis=lambda x:x)
        def operator(m):
            return NS(H=lambda x:m@x,transpose=lambda y:m.T@y)
        params = (operator(a.double()), wave,w,r,.05,torch.zeros_like(w),torch.zeros_like(w))
        h,stats = physics.reference(*params,Counter())
        l = a.double()*w.double()
        exact = w.double()*torch.linalg.solve(l.T@l+.05**2*torch.eye(6,dtype=torch.double),l.T@r.double())
        self.assertTrue(stats['qualified'])
        self.assertTrue(torch.allclose(h,exact,rtol=1e-9,atol=1e-10))
        h,stats = physics.reference(*params,Counter(),limit=1)
        self.assertIsNone(h)
        self.assertEqual(stats['stop'],'iteration_limit')
        self.assertNotIn('J_gap',stats)
        h,stats = physics.reference(operator(a.double()*0),*params[1:],Counter())
        self.assertEqual(stats['stop'],'zero_rhs')
        self.assertTrue(torch.equal(h,torch.zeros_like(h)))
        with self.assertRaisesRegex(ValueError,'SPD'):
            physics.reference(NS(H=lambda x:a.double()@x,transpose=lambda y:-a.double().T@y),
                              *params[1:],Counter())

    def test_cg2_and_ref_match_two_mode_dense(self):
        wave = NS(analysis=lambda x:x,synthesis=lambda x:x)
        a = torch.tensor([[1.,.2],[.7,-.3],[0.,.4]])
        d = torch.tensor([.15,.25])
        r = torch.tensor([.6,-.3,.2])
        op = NS(H=lambda x:a@x,transpose=lambda y:a.T@y)
        h,p = solver.solve(op,wave,d,r,.4,.05,Counter())
        _,w = solver.covariance(d,.4)
        a = a.double()
        exact = torch.linalg.solve(a.T@a+.05**2*torch.diag(w.double()**-2),a.T@r.double())
        ref,check = physics.reference(op,wave,w,r,.05,h/w,h,Counter())
        self.assertEqual(p['updates'],2)
        self.assertTrue(torch.allclose(h.double(),exact,atol=2e-6))
        self.assertTrue(torch.allclose(ref,exact,atol=1e-10,rtol=1e-10))
        self.assertLess(abs(check['J_gap']),1e-10)

    def test_split_and_measurement_expansion(self):
        for c in [ev.cases()[i] for i in [0,3]]:
            k = original_motion_kernel(0) if c['task']=='motion_deblur' else None
            x = torch.linspace(-1.,1.,3*32**2).reshape(1,3,32,32)
            payload,_,_ = prepared(c,x,k)
            op = physics.Physical(old.p0.operator(c,'cpu',size=32,kernel=k),32)
            q = physics.Evaluation(op,x,payload,metrics)(1.4*x)
            self.assertLess(q['clipped_mse'],q['raw_mse'])
            self.assertAlmostEqual(q['observed_mse'],q['clean_measurement_mse']+
                                   q['noise_mse']+q['noise_cross'],places=12)
            if k is not None:
                self.assertNotIn('null_mse',q)
                self.assertAlmostEqual(q['raw_mse'],q['periodic_strong_mse']+q['periodic_weak_mse'])
            else:
                self.assertAlmostEqual(q['raw_mse'],q['row_mse']+q['null_mse'])
                self.assertLess(q['proof']['relative_A_null'],1e-10)

    def test_frozen_panel(self):
        a = ev.archive()
        self.assertEqual([c['image_id'] for c in ev.cases()],['00000','00001','00009']*2)
        ev.qualify(a['common'],a['common'])
        for c in ev.cases():
            self.assertEqual(a['cases'][c['key']]['seed'],str(c['seed']))
            self.assertEqual(a['cases'][c['key']]['image_sha256'],c['image_sha256'])

    def test_true_kernel_and_clock(self):
        from modules.diffusion_model import _precompute_diffusion_params
        import numpy as np
        a = ev.archive()
        k = original_motion_kernel(0)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'motion_kernel.npy'
            np.save(p,k,allow_pickle=False)
            self.assertEqual(digest(p),a['common']['kernel']['sha256'])
            c = ev.cases()[3]
            op = old.p0.operator(c,'cpu',kernel=np.load(p,allow_pickle=False))
            self.assertEqual(old.TENSOR(op.kernel)['sha256'],a['cases'][c['key']]['blur_kernel_sha256'])
        self.assertEqual(old.p0.tensor_id(_precompute_diffusion_params()['alphas_cumprod']),
                         a['common']['alpha_clock'])
        for c in ev.cases():
            self.assertEqual(old.sampler(c),a['common']['controllers'][c['cell']]['sampler'])

    def test_admission_actions(self):
        from . import __main__ as cli
        x = torch.linspace(-.5,.5,3*96**2).reshape(1,3,96,96)
        k = original_motion_kernel(0)
        panel = ev.cases()
        class Engine:
            def prepare(self,cases,*args):
                self.prepared = {c['key']:prepared(c,x,k if c['task']=='motion_deblur' else None)
                                 for c in cases}
                return {key:row[2] for key,row in self.prepared.items()}
        cfg = {}
        cli.prepare(Engine(),panel,cfg)
        self.assertEqual(sum(x['physical_vjp'] for x in cfg['observation_actions'].values()),18)
