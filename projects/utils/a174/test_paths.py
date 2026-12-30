"""Executable CPU rehearsal: real A173 sealed attempts, A174 dispatch, simulated assets only."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from utils.a173 import plan, records, runtime as old
from utils.a173.test_records import Synthetic
from utils.test_a161_imagenet import SyntheticScore
from utils.diag_ffhq_four_tasks_unit import original_motion_kernel
from . import __main__ as cli, diagnostics, guard, reuse, sampling
from .plan import BASE, CARD, CLEAR, TREE, matrix

PIN = 'd'*40
read, save = records.read, records.save
METRICS = dict(psnr=25., ssim=.7, lpips=.25, raw_mse=.01)
SAMPLE = [dict(monotonic_seconds=2.,foreign_pids=[],gpu_uuid='cpu')]


def prepared(c, x, kernel):
    op = old.p0.operator(c,'cpu',size=x.shape[-1],kernel=kernel)
    y, details, gate = old.p0.observation(c,x,op=op)
    meta = {k:c[k] for k in ('measurement_protocol','measurement_seed','seed','sigma','key','image_sha256')}
    meta.update(generation_device='cpu', truth_sha256=old.TENSOR(x)['sha256'], mask=None,
                observed_noise_rms=details['observed_noise_rms'], y=old.TENSOR(y['y']),
                standard_noise=old.TENSOR(y['standard_noise']), gate=gate,
                effective_measurements=y['y'].numel(), historical_y={'status':'fixture'})
    return y,meta,plan.identity(meta)


def tiny(c):
    return old.p0.config(c['task'],size=32)


class Fixture(Synthetic):
    """Only one row needs a paid sampler to exercise the real cache/restore code.

    Other images use synthetic ledgers. The original 160-case seal, pointer,
    aggregated statistics, CSV, code and approval-card identity are still checked.
    """
    def __init__(self, root):
        super().__init__()
        self.root, self.calls = root, []
        self.x = torch.linspace(-.5,.5,3*32*32).reshape(1,3,32,32)
        self.net = SyntheticScore()
        self.net.sqrt_alphas_cumprod = self.net.alphas_cumprod.sqrt()
        self.net.sqrt_one_minus_alphas_cumprod = (1-self.net.alphas_cumprod).sqrt()
        self.key = matrix()[0]['key']
        self.prepared = prepared(matrix()[0],self.x,None)
        self.fake = Synthetic()
        self.is_parent = True
        self.stop = None
        self.reject = False

    def preflight(self, prior):
        pass

    def qualify(self, cases):
        config = dict(code=dict(commit=BASE if self.is_parent else PIN,tree=TREE),
            cases=cases, card_sha256=plan.digest(plan.CARD if self.is_parent else CARD),
            versions={}, model_library={}, history_sha256='fixture', blur_policy_sha256='fixture',
            motion_sha256='fixture', sr='DPS', manifest_sha256=plan.IMAGE_SHA,
            device={'uuid':'cpu'}, device_binding=dict(logical=0,uuid='cpu',index='cpu',requested='cpu'),
            metrics={}, precision='LEGACY_IEEE',
            kernel={'sha256':plan.KERNEL_SHA}, checkpoints={'imagenet':dict(sha256='fixture')},
            controllers={c['cell']:dict(sampler=tiny(c),grid=old.protocol.grid()[::-1]) for c in cases},
            assets=dict(imagenet_00000=dict(tensor=old.TENSOR(self.x),sha256=matrix()[0]['image_sha256'])))
        if not self.is_parent:
            self.parent = reuse.Parent(config,self.root)
        return config

    def prepare(self,cases,config,parent,ready):
        result = {}
        for c in cases:
            if c['key']==self.key:
                result[self.key] = self.prepared[2]
                continue
            with TemporaryDirectory() as d:
                row = self.fake(c,Path(d))
            result[c['key']] = plan.identity(row['observation'])
        return result

    def __call__(self,c,folder):
        if self.is_parent and c['key']!=self.key:
            return self.fake(c,folder)
        self.calls.append(c['key'])
        if c['key']==self.stop:
            raise RuntimeError('CPU fixture interrupted')
        if c['key']==self.key:
            if self.is_parent:
                row = old.sample(c,self.net,None,self.x,None,None,folder,prepared=deepcopy(self.prepared))
            else:
                if self.reject:
                    real = self.parent.select
                    def changed(*args):
                        source, warm = real(*args)
                        warm['grams'][0]['gamma'] += 1.
                        return source, warm
                    self.parent.select = changed
                row = sampling.attempt(c,self.net,self.x,None,folder,self.prepared,self.parent,self.cold_reason)
            sha = guard.save(folder/'load.json',SAMPLE)
            if not self.is_parent:
                row['artifacts']['load.json'] = sha
            row.update(timing_status=CLEAR)
            return row
        row = self.fake(c,folder)
        row['artifacts'] = {name:sha256(b'fixture data').hexdigest() for name in records.artifacts(c)}
        row['artifacts']['run.json'] = guard.save(folder/'run.json',{'status':'complete'})
        row['artifacts']['load.json'] = guard.save(folder/'load.json',SAMPLE)
        row.update(source=dict(path='cold',reason='fixture',clock_ok=True),audit={},timing_status=CLEAR)
        if diagnostics.probe(c):
            row['audit'] = dict(terminal={'K0':{},'K1':{}},directions=[dict(t=t) for t in diagnostics.PROBES])
        row['pairing'].update(prefix_artifact=plan.digest(folder/'prefix.pt'),
                             first_gram_by_arm={k:dict(status='passed') for k in ('K0','K1')})
        for arm in row['arms'].values():
            arm.update(pairing_sha256=plan.identity(row['pairing']))
        row['arms']['B']['work'] = dict(mean_J_ratio=.4,max_normal_relative=.2,stops={})
        return row


class Paths(TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.top = Path(temp.name).resolve()
        cls.parent = cls.top/'sealed-P0'
        cls.parent.mkdir()
        cls.engine = Fixture(cls.parent)
        for context in (patch.object(old,'sampler',tiny), patch.object(old.p0,'metrics',side_effect=lambda *_:dict(METRICS))):
            context.start()
            cls.addClassCleanup(context.stop)
        with redirect_stdout(io.StringIO()):
            records.run(cls.parent,'P0',cls.engine)
        save(cls.parent/'identity.json',dict(pin=BASE,batch='P0',card_sha256=plan.digest(plan.CARD)))
        cls.engine.is_parent = False
        cls.record = read(cls.parent/'publish/records.json')[cls.engine.key]
        cls.directory = cls.parent/'cases'/cls.engine.key/cls.record['attempt']
        (cls.directory.parent/'attempt-latest-but-failed').mkdir()
        cls.engine.calls.clear()

    def setUp(self):
        self.engine.stop, self.engine.reject = None, False
        self.engine.calls.clear()
        root = self.top/self._testMethodName/(self._testMethodName+'-screen')
        root.mkdir(parents=True)
        self.args = SimpleNamespace(root=root,pin=PIN,gpu='cpu')
        save(root/'identity.json',guard.identity(root,PIN,'cpu',plan.digest(CARD)))
        self.output, self.err = io.StringIO(), io.StringIO()
        self.addCleanup(setattr,self.engine,'reject',False)

    def drive(self):
        with patch.object(cli,'Production',return_value=self.engine), patch.object(cli.approval,'verify'), \
             patch.object(cli,'publish'),redirect_stdout(self.output),redirect_stderr(self.err):
            return cli.dispatch(self.args)

    def result(self):
        root = self.args.root
        self.assertEqual(self.drive(),0)
        self.assertIn((root/'publish/SUMMARY.txt').read_text(),self.output.getvalue())
        return read(root/'publish/records.json')[self.engine.key],read(root/'publish/statistics.json')

    def damage(self, path, replacement=None):
        original = path.read_bytes()
        self.addCleanup(path.write_bytes,original)
        if replacement is None:
            path.unlink()
        else:
            path.write_bytes(replacement)

    def test_good_then_interrupt_resume_and_sync_only(self):
        snapshot = {str(p):plan.digest(p) for p in self.parent.rglob('*') if p.is_file()}
        self.engine.stop = matrix()[1]['key']
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            self.drive()
        self.assertEqual(read(self.args.root/'status.json')['status'],'failed')
        self.engine.stop = None
        row, result = self.result()
        self.assertEqual(row['source']['path'],'controls',row['source'])
        self.assertEqual(row['source']['attempt'],self.directory.name)
        for name in ('K0.pt','K1.pt','prefix.pt','K0_trace.json','K1_trace.json'):
            self.assertEqual(row['artifacts'][name],self.record['artifacts'][name])
        self.assertEqual(row['arms']['K1']['seconds'],self.record['arms']['K1']['seconds'])
        self.assertEqual(result['actual']['actual_F'],19*360+30)
        self.assertEqual(result['actual']['optimizer_B'],19*12+1)
        self.assertEqual(self.engine.calls.count(self.engine.key),1)
        self.assertEqual(len(row['audit']['directions']),3)
        count = row['arms']['B']['counts']
        self.assertEqual(count['forwards'],30)
        self.assertEqual(count['input_vjp_attempts'],0)
        self.assertEqual(count['physical_vjp_completed'],count['base_adjoint_actions'])
        self.assertGreater(count['resizer_backward_replays'],0)
        self.assertEqual(self.drive(),0)
        self.assertEqual(len(self.engine.calls),21)
        self.assertEqual(snapshot,{str(p):plan.digest(p) for p in self.parent.rglob('*') if p.is_file()})
        self.damage(self.args.root/'publish/SUMMARY.txt',b'damaged')
        with self.assertRaisesRegex(ValueError,'Corrupt'):
            self.drive()

    def test_before_first_digest_damage_cannot_commit(self):
        real = old.parent.gallery
        for route,file,limit in [('controls','B.pt',0),('prefix','B.pt',2),
                                 ('prefix','B_trace.json',2),('cold','B.pt',2)]:
            def truncate(folder,c,*args):
                real(folder,c,*args)
                path = folder/file
                raw = path.read_bytes()
                path.write_bytes(raw[:len(raw)//limit if limit else 0])
            original = reuse.Parent.select
            def select(parent,*args):
                if route=='prefix':
                    parent.prior.pop('device_binding',None)
                elif route=='cold':
                    parent.error = 'missing prefix'
                return original(parent,*args)
            with self.subTest(route=route,file=file), patch.object(old.parent,'gallery',truncate), \
                 patch.object(reuse.Parent,'select',select),patch.object(cli.approval,'verify'), \
                 patch.object(cli,'Production',return_value=self.engine),patch.object(cli,'publish') as send, \
                 redirect_stdout(self.output),self.assertRaisesRegex(ValueError,'Artifact drift'):
                cli.dispatch(self.args)
            send.assert_not_called()
            self.assertNotIn('A174 complete',self.output.getvalue())
            self.assertEqual(read(self.args.root/'status.json')['status'],'failed')
            self.assertFalse((self.args.root/'publish').exists())
            path = self.args.root/'cases'/self.engine.key
            self.assertFalse((path/'completed.json').exists())
        costs = [read(f)['cost']['counts']['forwards'] for f in path.glob('*/failure.json')]
        self.assertEqual(sorted(costs),[30,90,90,360])

    def test_motion_clock_requires_real_prefix_timing(self):
        case = matrix()[10]
        kernel = original_motion_kernel(0)
        c = self.engine
        prep = prepared(case,c.x,kernel)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            p0case = next(x for x in plan.matrix('P0') if x['key']==case['key'])
            before = old.sample(p0case,c.net,None,c.x,kernel,None,folder,prepared=deepcopy(prep))
            save(folder/'load.json',SAMPLE)
            before.update(case=p0case,timing_status=CLEAR,artifacts={
                          k:plan.digest(folder/k) for k in records.artifacts(p0case)},
                          attempt='attempt-motion')
            c.qualify(matrix())
            parent = c.parent
            payload,meta,_ = prep
            data = dict(row=before,folder=folder,prefix=reuse.tensor((folder/'prefix.pt').read_bytes()),
                        traces={a:read(folder/(a+'_trace.json')) for a in ('K0','K1')})
            args = (case,payload,meta,reuse.streams(case,'cpu',c.x.shape),sampling.Fork(case,meta))
            with patch.object(parent,'_prefix',return_value=data):
                source,_ = parent.select(*args)
                self.assertEqual(source['path'],'controls',source)
                (folder/'K0.pt').unlink()
                source,_ = parent.select(*args)
                self.assertEqual(source['path'],'prefix',source)
                self.assertTrue(source['clock_ok'])
                parent.prior.pop('device_binding')
                source,warm = parent.select(*args)
                self.assertIsNone(warm)
                self.assertEqual(source['path'],'cold')
                self.assertTrue(source['clock_ok'])
                self.assertFalse(source['previous_clock_ok'])
                with TemporaryDirectory() as new:
                    current = Path(new).resolve()
                    row = sampling.attempt(case,c.net,c.x,kernel,current,prep,parent)
                    self.assertEqual(row['source']['path'],'cold')
                    self.assertEqual(sum(item['forwards'] for item in
                                         read(current/'run.json')['counts'].values()),360)
                    self.assertTrue(torch.equal(reuse.tensor((folder/'K1.pt').read_bytes()),
                                                reuse.tensor((current/'K1.pt').read_bytes())))

    def test_missing_output_replays_controls(self):
        self.damage(self.directory/'K0.pt')
        row, result = self.result()
        self.assertEqual(row['source']['path'],'prefix',row['source'])
        self.assertEqual(result['actual']['actual_F'],19*360+90)
        self.assertEqual(row['pairing']['prefix_artifact'],self.record['pairing']['prefix_artifact'])

    def test_missing_prefix_cold(self):
        self.damage(self.directory/'prefix.pt')
        row, stats = self.result()
        self.assertEqual(row['source']['path'],'cold')
        self.assertIn('Missing',row['source']['reason'])
        self.assertEqual(stats['actual']['actual_F'],7200)
        self.assertEqual(row['pairing']['final_cpu_rng'],self.record['pairing']['final_cpu_rng'])
        for arm in ('K0','K1'):
            path = self.args.root/'cases'/self.engine.key/row['attempt']/(arm+'.pt')
            self.assertTrue(torch.equal(reuse.tensor(path.read_bytes()),
                                        reuse.tensor((self.directory/(arm+'.pt')).read_bytes())))

    def test_corrupt_prefix_cold(self):
        self.damage(self.directory/'prefix.pt',b'not a torch object')
        row, _ = self.result()
        self.assertEqual(row['source']['path'],'cold')
        self.assertIn('Damaged prefix.pt',row['source']['reason'])

    def test_mismatched_entry_gram_cold_paid_attempt(self):
        self.engine.reject = True
        row, stats = self.result()
        self.assertEqual(row['source']['path'],'cold')
        self.assertIn('Gram',row['source']['reason'])
        self.assertEqual(stats['costs']['retry_counts_lower_bound']['forwards'],1)
        self.assertEqual(stats['actual']['actual_F'],7200)

    def test_parent_pin_seal_adam_rng(self):
        cfg = self.engine.qualify(matrix())
        prefix = reuse.tensor((self.directory/'prefix.pt').read_bytes())
        case = matrix()[0]
        expected = reuse.streams(case,'cpu',self.engine.x.shape)
        adapter = sampling.Fork(case,self.engine.prepared[1])
        for key in ('entry_cpu_rng','final_cpu_rng','initial_noise'):
            route,_ = self.engine.parent.select(case,*self.engine.prepared[:2],dict(expected,**{key:{}}),adapter)
            self.assertEqual(route['path'],'cold')
        proof = self.engine.parent.prior.pop('device_binding')
        source,_ = self.engine.parent.select(case,*self.engine.prepared[:2],expected,adapter)
        self.assertEqual(source['path'],'prefix')
        self.assertFalse(source['clock_ok'])
        self.engine.parent.prior['device_binding'] = proof
        real = reuse.verified_bytes
        def mixed(folder,name,digest):
            data = real(folder,name,digest)
            return b'[{"gpu_uuid":"other","foreign_pids":[]}]' if name=='load.json' else data
        with patch.object(reuse,'verified_bytes',mixed):
            source,_ = self.engine.parent.select(case,*self.engine.prepared[:2],expected,adapter)
            self.assertEqual(source['path'],'prefix')
            self.assertFalse(source['clock_ok'])
        prefix['optimizer']['state'][0]['step'] += 1
        with self.assertRaisesRegex(ValueError,'Adam'):
            reuse.check_entry(prefix,adapter.sampler,adapter.grid,expected)
        cfg['device'] = {'uuid':'different'}
        route,_ = self.engine.parent.select(case,*self.engine.prepared[:2],expected,adapter)
        self.assertEqual(route['path'],'prefix')
        self.assertFalse(route['clock_ok'])
        self.damage(self.parent/'identity.json', b'{}')
        self.assertIn('identity',reuse.Parent(cfg,self.parent).error)

    def test_bad_seal_missing_control_trace_protocol_and_clock(self):
        cfg = self.engine.qualify(matrix())
        c = matrix()[0]
        args = (c,*self.engine.prepared[:2],reuse.streams(c,'cpu',self.engine.x.shape),
                sampling.Fork(c,self.engine.prepared[1]))
        for k in ('precision','sr','versions'):
            self.assertIn('differs',reuse.Parent(dict(cfg,**{k:'unexpected'}),self.parent).error)
        self.damage(self.directory/'K0_trace.json',b'[]')
        source, warm = self.engine.parent.select(*args)
        self.assertEqual(source['path'],'prefix')
        self.assertEqual(set(warm['traces']),{'K1'})
        self.damage(self.directory/'load.json',b'[]')
        source, _ = self.engine.parent.select(*args)
        self.assertFalse(source['clock_ok'])
        self.damage(self.parent/'publish/manifest.json',b'{}')
        self.assertIn('sealed',reuse.Parent(cfg,self.parent).error)

    def test_degenerate_gram_still_checks_branch(self):
        zero = dict(resolved=False,reason='ZERO_RESPONSE_OR_RESIDUAL',noise_energy=0.,weight=0.,gamma=0.)
        self.assertEqual(reuse.match(zero,zero,1)['status'],'passed')
        with self.assertRaises(reuse.RejectPrefix):
            reuse.match(zero,dict(zero,gamma=.1),1)

    def test_real_motion_cold_no_network_derivatives(self):
        c = matrix()[10]
        kernel = original_motion_kernel(0)
        x, net = self.engine.x,self.engine.net
        with TemporaryDirectory() as d:
            row = sampling.attempt(c,net,x,kernel,Path(d).resolve(),prepared(c,x,kernel),
                                   reuse.Parent({},Path(d)),None)
        self.assertEqual(row['source']['path'],'cold')
        self.assertEqual(row['arms']['B']['counts']['input_vjp_attempts'],0)
        self.assertEqual(row['arms']['B']['counts']['physical_vjp_completed'],0)
        self.assertIn('rank unknown',row['audit']['terminal']['K0']['kind'])
