"""Regression tests for the independent review of f616b6de."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import plan, records, sync, __main__ as cli
from .test_records import Synthetic, PIN


class Engine(Synthetic):
    def qualify(self, cases):
        return dict(super().qualify(cases), checkpoints={'ffhq':'a','imagenet':'b'},
            assets={c['dataset']+'_'+c['image_id']:c['image_sha256'] for c in cases},
            controllers={c['cell']:c['dataset'] for c in cases},
            **{k:'same' for k in ('manifest_sha256','model_library','kernel','metrics',
                                   'versions','device','precision')})

    def __call__(self, case, folder):
        row = super().__call__(case, folder)
        row['timing_status'] = 'unknown'
        row['pairing'].update({k:'same' for k in ('initial_noise','entry_cpu_rng','entry_cuda_rng',
                                                   'final_cpu_rng','final_cuda_rng')})
        for arm, item in row['arms'].items():
            item.update(psnr=23.+int(arm=='K1'), pairing_sha256=plan.identity(row['pairing']))
        return row


class Review(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def path(self, batch):
        return self.root/(self.root.name+'-'+batch)

    def make(self, batch, engine=None):
        folder = self.path(batch)
        folder.mkdir(exist_ok=True)
        records.save(folder/'identity.json',dict(pin=PIN,batch=batch,card_sha256=plan.digest(plan.CARD)))
        with redirect_stdout(StringIO()):
            records.run(folder, batch, engine or Engine())
        return folder

    def test_block_stale_approval(self):
        f = self.root/'card'
        f.write_text('测测独立初评｜通过｜a｜b｜c\n鞭鞭方向把控｜通过｜x｜y｜z\n测测独立初评｜退回｜甲｜2026-12-29｜修正\n')
        with patch.object(cli,'CARD',f), self.assertRaises(ValueError):
            cli.approved()

    def test_no_seed_collision_even_on_super_resolution(self):
        for b in plan.BATCHES:
            for c in plan.matrix(b):
                self.assertNotIn(c['seed'], [c[k] for k in ('measurement_seed','mask_seed','kernel_seed')])

    def test_url_proxy(self):
        with patch.dict(os.environ,dict(HOME=str(self.root), HTTP_PROXY='fake')):
            (self.root/'.gitconfig').write_text(
                '[http]\n proxy = http://generic.invalid\n[http "https://github.com/"]\n'
                ' proxy = http://127.0.0.1:54321\n[http "'+sync.TLS+'"]\n proxy = http://specific.invalid\n'
                ' version = HTTP/2\n[credential]\n helper = dummy\n')
            def match(prop):
                return subprocess.check_output(['git','config','--get-urlmatch',prop,sync.TLS],
                      cwd=self.root,env=sync.environment(None),text=True).strip()
            self.assertEqual(match('http.proxy'),'')
            self.assertEqual(match('http.version'),'HTTP/1.1')
            self.assertEqual(match('credential.helper'),'dummy')
            self.assertEqual(os.environ['HTTP_PROXY'],'fake')

    def test_corrupt_parent_before_samples_and_reupload(self):
        parent = self.make('P0')
        after = self.make('P2')
        (parent/'publish/records.json').write_text('corrupt')
        runner = Engine()
        with self.assertRaises(ValueError):
            self.make('P3',runner)
        self.assertEqual(runner.calls,0)
        with self.assertRaises(ValueError):
            sync.verified(after,'P2',PIN)

    def test_standalone_has_no_implicit_promotion(self):
        standalone = self.make('P3')
        sync.verified(standalone,'P3',PIN)
        runner = Engine()
        with self.assertRaises(ValueError):
            self.make('P0',runner)
        self.assertEqual(runner.calls,0)

    def test_drift_at_first_pair_stops_immediately(self):
        class Drift(Engine):
            def __call__(self, case, folder):
                row = super().__call__(case, folder)
                row['pairing']['initial_noise'] = 'other'
                for a in row['arms'].values():
                    a['pairing_sha256'] = plan.identity(row['pairing'])
                return row
        self.make('P0')
        runner = Drift()
        with self.assertRaises(ValueError):
            self.make('P2', runner)
        self.assertEqual(runner.calls,1)
        self.assertFalse(list(self.path('P2').rglob('completed.json')))

    def test_prevalidate_before_stdout_and_network(self):
        folder = self.make('P1P')
        (folder/'publish/SUMMARY.txt').write_text('BROKEN')
        with patch.object(cli,'approved'),patch.object(cli,'publish') as remote,redirect_stdout(StringIO()) as out:
            with self.assertRaises(ValueError):
                cli.dispatch(SimpleNamespace(root=folder,batch='P1P',pin=PIN))
        self.assertNotIn('BROKEN',out.getvalue())
        remote.assert_not_called()

    def test_all_prior_seals_are_rechecked_on_queue_resume(self):
        p0 = self.make('P0')
        p2 = self.make('P2')
        (self.root/'.linked').touch()
        (p2/'publish/records.json').write_text('corrupt')
        with patch.object(cli,'approved'), patch.object(cli,'publish') as remote, redirect_stdout(StringIO()):
            with self.assertRaises(ValueError):
                cli.dispatch(SimpleNamespace(root=p0,batch='P0',pin=PIN))
        remote.assert_not_called()

    def test_host_or_version_mismatch_stops_before_sample(self):
        class Changed(Engine):
            def qualify(self, cases):
                return dict(super().qualify(cases),device='other driver')
        self.make('P0')
        runner = Changed()
        with self.assertRaisesRegex(ValueError,'P0 protocol differs'):
            self.make('P3',runner)
        self.assertEqual(runner.calls,0)

    def test_p3_reject_control_metric_drift_before_second_pair(self):
        class Drift(Engine):
            def __call__(self,c,folder):
                row = super().__call__(c,folder)
                row['arms']['K0']['psnr'] += .01
                return row
        self.make('P0')
        runner = Drift()
        with self.assertRaisesRegex(ValueError,'shared control metric'):
            self.make('P3',runner)
        self.assertEqual(runner.calls,1)

    def test_early_p2_rng_and_level_guards(self):
        for field in [*records.link.RNG,'y']:
            class Drift(Engine):
                def __call__(self,case,folder):
                    row = super().__call__(case,folder)
                    if case['sigma'] == .1:
                        if field == 'y':
                            row['observation']['y']['sha256'] = plan.identity(case['key'].replace('_n100','_n025'))
                        else:
                            row['pairing'][field] = 'other'
                        for a in row['arms'].values():
                            a.update(pairing_sha256=plan.identity(row['pairing']),
                                     observation_sha256=row['observation']['y']['sha256'])
                    return row
            runner = Drift()
            with self.subTest(field=field), TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                with self.assertRaisesRegex(ValueError,'RNG drift|Reused y'):
                    records.run(Path(tmp),'P2',runner)
                self.assertEqual(runner.calls,21)

    def test_sealed_independent_cannot_gain_or_lose_parent(self):
        solo = self.make('P3')
        with TemporaryDirectory() as other:
            folder = Path(other)/self.path('P0').name
            folder.mkdir()
            with redirect_stdout(StringIO()):
                records.run(folder,'P0',Engine())
            folder.rename(self.path('P0'))
        with self.assertRaisesRegex(ValueError,'standalone mode changed'):
            sync.verified(solo,'P3',PIN)
        p2 = self.make('P2')
        self.path('P0').rename(self.root/'displaced')
        with self.assertRaisesRegex(ValueError,'standalone mode changed'):
            sync.verified(p2,'P2',PIN)

    def test_timing_screen_exploratory_only(self):
        p0 = self.make('P0')
        stats = records.read(p0/'publish/statistics.json')
        for cell in stats['cells'].values():
            self.assertEqual(cell['timing_status'],{'unknown':20})
            self.assertTrue(cell['comparisons']['K1-K0']['joint_screen'])
            self.assertFalse(cell['comparisons']['K1-K0']['qualified_screen'])

    def test_queue_approval_history_and_digests(self):
        from hashlib import sha256
        from datetime import date
        from . import approval
        card = self.root/'card.md'
        source = self.root/'sampler.py'
        def git(*args):
            return subprocess.check_output(['git','-c','core.hooksPath=/dev/null','-c','user.name=Test',
                '-c','user.email=test@localhost',*args],cwd=self.root,text=True).strip()
        def commit():
            git('add','card.md','sampler.py')
            git('commit','-qm','fixture')
            return git('rev-parse','HEAD')
        git('init','-q')
        card.write_text('prior rejection\n'+approval.MARKER)
        source.write_text('original')
        ref = commit()
        original, digest = approval.content(self.root,ref,card)
        body = sha256(original).hexdigest()
        suffix = '｜通过｜fixture reviewer and model｜'+date.today().isoformat()+'｜'+ref+'｜'+body+'｜'+digest+'｜test\n'
        first, second = [r+suffix for r in approval.ROLES]
        card.write_text(original.decode()+first)
        pin = commit()
        with self.assertRaises(ValueError):
            approval.verify(self.root,card,card.read_text(),pin)
        good = card.read_text()+second
        card.write_text(good)
        pin = commit()
        self.assertEqual(approval.verify(self.root,card,good,pin)['candidate'],ref)
        for bad in [good+first,good.replace('通过','退回'),good.replace('通过','待评'),
                    good.replace(digest,'a'*64),good.replace(body,'f'*64),good.replace('prior','new'),
                    good.replace(date.today().isoformat(),'2026-02-30'),good.replace(ref,ref[:9])]:
            with self.assertRaises(ValueError):
                approval.verify(self.root,card,bad,pin)
        source.write_text('changed')
        with self.assertRaises(ValueError):
            approval.verify(self.root,card,good,commit())

    def test_capacity_remaining_only(self):
        from . import accounting
        cases = list(plan.matrix('P0'))
        with patch.object(accounting.shutil,'disk_usage',return_value=SimpleNamespace(free=2 << 30)):
            with self.assertRaisesRegex(ValueError,'Insufficient storage'):
                accounting.admit(self.root,cases)
            for c in cases[:-1]:
                records.save(self.root/'cases'/c['key']/'completed.json',{})
            remaining = accounting.admit(self.root,cases)
            self.assertEqual(remaining['pending'],1)
            self.assertGreaterEqual(remaining['bytes']['prefix'],71575089)
            self.assertGreaterEqual(remaining['bytes']['assembly'],len(cases)*accounting.MIB)
        small = accounting.capacity(self.root,list(plan.matrix('P1P')))
        self.assertNotIn('prefix',small['bytes'])

    def test_archive_encodings_and_drift(self):
        import torch
        from . import archive, runtime
        cases = [c for b in plan.BATCHES for c in plan.matrix(b)]
        observed = archive.historical(cases)
        self.assertEqual(sum(v is not None for v in observed.values()),200)
        x = torch.arange(24).reshape(1,3,4,2).float()
        for encoding, hash_fn in [('typed',runtime.TENSOR),('raw',runtime.p0.tensor_id)]:
            expected = [encoding,hash_fn(x)['sha256'],{}]
            self.assertEqual(archive.compare(cases[0],{'y':x},expected)['status'],'matched')
            with self.assertRaisesRegex(ValueError, 'Historical y'):
                archive.compare(cases[0],{'y':x+1},expected)
        with self.assertRaisesRegex(ValueError,'same random stream'):
            runtime.independent(x,x.reshape(-1)[:8])

    def test_dps_third_forward_ledger(self):
        import torch
        from contextlib import redirect_stderr
        from modules.wavelet import OrthogonalDWT2D
        from utils import test_a160_multimodel_multitask_main as tiny
        from . import runtime as r
        m = tiny.TinyModel()
        c = list(plan.matrix('P1D'))[40]
        cfg = r.native_config(c,r.parent.a160.dps_config())
        x = torch.linspace(-.83,.73,3*256*256).reshape(1,3,256,256)
        calls = []
        def fail(module,args):
            calls.append(1)
            if len(calls) == 3:
                raise RuntimeError('third call')
        def do(case,folder):
            return r.sample(case,m,OrthogonalDWT2D(),x,None,cfg,folder)
        with redirect_stderr(StringIO()),m.model.register_forward_pre_hook(fail), \
             r.rt.native.dps_reference_scope(),patch.object(torch.cuda,'synchronize',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'third call'):
                records.get_case(self.root,c,'fake',do)
        data = records.read(next(self.root.rglob('failure.json')))['cost']
        self.assertEqual(data['counts']['forward_attempts'],3)
        self.assertEqual(data['counts']['forwards'],2)
        self.assertEqual(data['counts']['input_vjp_completed'],2)
        self.assertGreater(data['elapsed_seconds'],0)
        self.assertIn('operator.H',data['counts'])
        self.assertIn('physical_Ht_vjp_completed',data['counts'])
