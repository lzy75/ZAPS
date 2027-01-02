"""No GPU. Real A174 frozen prefixes, full suffixes, operators, optimizer and counters."""
import csv
from contextlib import ExitStack
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

from utils.a173 import runtime
from utils.a173.plan import digest
from utils.a174 import sampling
from utils.a174.test_paths import Fixture, prepared
from utils.a175 import evidence as prior
from utils.a175.test_mechanism import metrics, parent_fixture, original_motion_kernel
from . import rules, study, trajectory, evidence


def fixture(home,case,model,x,kernel):
    data = prepared(case,x,kernel)
    root,a,d = parent_fixture(home,case,x,model,kernel,data)
    p = prior.Parent(root,a)
    source,warm = p.select(case,sampling.Fork(case,data[1]),data[0],
                          study.reuse.streams(case,model.device,x.shape),data[1])
    frozen = dict(source={k:source[k] for k in ('manifest','attempt','prefix_sha256')},
        expected=study.reuse.streams(case,model.device,x.shape),prefix=study.learned(warm['prefix']),
        endpoints={k:runtime.p0.tensor_id(v) for k,v in warm['outputs'].items()},
        terminal={k:runtime.p0.metrics(v,x) for k,v in warm['outputs'].items()},innovations={})
    return [case,model,x,kernel,data,p,frozen],d


class TestFork(TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(patch.object(runtime.p0,'metrics',metrics))
        stack.enter_context(patch.object(runtime,'sampler',lambda c:runtime.p0.config(c['task'],size=32)))
        cls.home = Path(stack.enter_context(TemporaryDirectory())).resolve()
        engine = Fixture(cls.home)
        cls.args,cls.d = fixture(cls.home,prior.cases()[0],engine.net,engine.x,None)

    def test_identical_restarts(self):
        old = {p:digest(p) for p in self.d.parent.parent.rglob('*') if p.is_file()}
        row = study.analyze(*self.args,{},folder=self.home,audit_repeat=True)
        self.assertEqual(old,{p:digest(p) for p in old})
        self.assertEqual(row['history_issues'],[])
        self.assertEqual(row['ledger']['total']['forwards'],132)
        self.assertEqual(row['ledger']['total']['optimizer_backward_completed'],2)
        self.assertTrue(all(v['bitwise'] for v in row['checks'].values()))
        snap = self.home/(row['key']+'_cuts.pt')
        self.assertEqual(digest(snap),row['ledger']['cuts_sha256'])
        states = study.reuse.tensor(snap.read_bytes())
        self.assertEqual({a:runtime.p0.tensor_id(x) for a,x in states['outputs'].items()},
                         row['ledger']['endpoints'])
        for a,(base,n) in trajectory.SWAPS.items():
            log = row['ledger']['steps']
            self.assertEqual(len(log[a]),n)
            self.assertEqual(log[a][0]['t'],trajectory.CUTS[n])
            self.assertEqual(log[base][-n-1]['next_t'],log[a][0]['t'])
            cut = states['cuts'][base][trajectory.CUTS[n]]
            self.assertEqual(log[a][0]['x'],trajectory.sha(cut['x']))
            self.assertEqual(log[a][0]['before'],trajectory.stamp(cut['rng']))
            self.assertEqual(log[a][0]['policy'],'B' if base=='00' else 'K0')
            self.assertIsNone(log[a][-1]['draw'])
            for k in ('x','r','m','draw','innovation','after','before','step','next_t'):
                fake = deepcopy(log[a])
                fake[0][k] = 'changed'
                with self.assertRaisesRegex(ValueError,'Fork mismatch'):
                    trajectory.paired(log[base],fake)

    def test_motion_unswitched_restarts(self):
        args,_ = fixture(self.home/'motion',prior.cases()[3],self.args[1],self.args[2],original_motion_kernel(0))
        row = study.analyze(*args,{},audit_repeat=True)
        self.assertEqual(row['history_issues'],[])
        self.assertEqual(row['ledger']['total']['repeat_F'],36)
        self.assertTrue(all(v['bitwise'] for v in row['checks'].values()))

    def test_identity_drift(self):
        for k in ('seed','standard_noise_sha256','observation_sha256'):
            with patch.dict(self.args[5].fixed['cases'][self.args[0]['key']],{k:'wrong'}):
                with self.assertRaisesRegex(ValueError,'fixed case mismatch'):
                    study.analyze(*self.args,{})
        with patch.dict(self.args[6]['expected'],{'entry_cpu_rng':'wrong'}):
            with self.assertRaisesRegex(ValueError,'RNG stream mismatch'):
                study.analyze(*self.args,{})
        with patch.dict(self.args[6]['innovations'],{'24':'invalid'}):
            with self.assertRaisesRegex(ValueError,'innovation mismatch'):
                study.analyze(*self.args,{})

    def test_broken_parent(self):
        for key in ('prefix.pt','K0.pt','B_trace.json'):
            path = self.d/key
            with ExitStack() as stack:
                stack.callback(path.write_bytes,path.read_bytes())
                path.write_bytes(b'broken')
                row = study.analyze(*self.args,{})
            self.assertEqual(row['ledger']['source']['path'],'cold')
            self.assertTrue(row['ledger']['source']['reasons'])
            self.assertEqual(row['ledger']['total']['forwards'],366)
            self.assertEqual(row['ledger']['total']['optimizer_backward_completed'],11)
            self.assertTrue(row['history_issues'])
            self.assertTrue(row['current_paired'])
            self.assertFalse(row['history_eligible'])
            self.assertEqual(row['effects']['undefined'],['nonpositive G'])
            self.assertIsNone(row['effects']['windows']['15']['joint'])

    def test_rejected_gram_and_cost(self):
        select = prior.Parent.select
        def reject(*a):
            src,cache = select(*a)
            cache['grams']['K0']['gamma'] += 1.
            return src,cache
        with patch.object(prior.Parent,'select',reject):
            row = study.analyze(*self.args,{})
        log = row['ledger']
        self.assertEqual(log['source']['path'],'cold')
        self.assertEqual(log['total']['forwards'],367)
        self.assertEqual(log['rejected']['11']['counts']['forwards'],1)
        self.assertEqual(log['total']['rejected_F'],1)
        self.assertTrue(row['current_paired'])
        self.assertFalse(row['history_eligible'])
        self.assertEqual(row['effects']['undefined'],['nonpositive G'])

    def test_quality_mismatch_does_not_select_rerun(self):
        with patch.dict(self.args[6]['terminal']['K0'],{'lpips':.4}):
            row = study.analyze(*self.args,{})
        self.assertEqual(row['ledger']['total']['forwards'],96)
        self.assertEqual(row['history_issues'],['Archived quality mismatch K0'])
        self.assertTrue(row['current_paired'])
        self.assertFalse(row['history_eligible'])
        self.assertEqual(row['effects']['undefined'],['nonpositive G'])

    def six_cases(self):
        from time import monotonic
        rows = []
        for case in prior.cases():
            size = 96 if case['task']=='super_resolution' else 32
            kernel = original_motion_kernel(0) if size==32 else None
            x = torch.linspace(-.5,.5,3*size*size).reshape(1,3,size,size)
            with patch.object(runtime,'sampler',lambda c:runtime.p0.config(c['task'],size=size)):
                args,d = fixture(self.home/self.id()/case['key'],case,self.args[1],x,kernel)
                start = monotonic()
                row = study.analyze(*args,{})
                row['wall_seconds'] = monotonic()-start
            self.assertEqual(row['history_issues'],[])
            self.assertTrue(all(v['bitwise'] for v in row['checks'].values()))
            self.assertEqual(row['ledger']['image_metric_calls'],34)
            self.assertEqual(row['ledger']['clean_readouts'],96)
            self.assertGreater(row['ledger']['phases']['00']['backward_seconds'],0.)
            self.assertEqual(row['ledger']['phases']['01']['backward_seconds'],0.)
            self.assertEqual([len(row['ledger']['steps'][a]) for a in trajectory.ARMS],
                             [30,30,15,15,2,2,1,1])
            for a,q in row['terminal'].items():
                self.assertAlmostEqual(q['observed_mse'],q['clean_measurement_mse']+q['noise_mse']+q['noise_cross'])
                if size==32:
                    self.assertNotIn('null_mse',q)
                    self.assertAlmostEqual(q['raw_mse'],q['periodic_strong_mse']+q['periodic_weak_mse'])
                else:
                    self.assertLess(q['proof']['relative_A_null'],1e-10)
                    self.assertAlmostEqual(q['raw_mse'],q['row_mse']+q['null_mse'])
            rows.append(row)
        return rows

    def test_six_and_export(self):
        from . import output
        rows = self.six_cases()
        files = output.summarize(rows,'a'*40,sum(r['wall_seconds'] for r in rows))
        stats = json.loads(files['statistics.json'])
        self.assertEqual(stats['observed']['forwards'],576)
        self.assertEqual(stats['observed']['optimizer_backward_completed'],12)
        self.assertEqual(stats['observed']['physical_vjp_attempts'],stats['observed']['physical_vjp_completed'])
        self.assertEqual(stats['observed']['input_vjp_attempts']+stats['observed']['input_jvp_attempts'],0)
        self.assertEqual(stats['observed']['short_F'],36)
        self.assertEqual(stats['observed']['cross_F'],180)
        for cell in stats['cells'].values():
            self.assertEqual((cell['planned'],cell['current_paired'],cell['current_defined']),(3,3,0))
            self.assertEqual((cell['history_eligible'],cell['history_defined']),(3,0))
        table = list(csv.DictReader(io.StringIO(files['paired_per_image.csv'].decode())))
        self.assertEqual(len(table),48)
        self.assertEqual(sum(r['image_id']=='00009' for r in table),16)
        for key in ('00000','00001','00009','NA','periodic','row_mse','noise_cross'):
            self.assertIn(key,files['SUMMARY.txt'].decode())
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            output.summarize(rows[1:],'a'*40,0)
        print('Synthetic CPU cases seconds',stats['seconds_before_export'],stats['observed'])

    def test_positive_cold_and_history_subset(self):
        """Same outputs and paired effects with and without the original K0 file."""
        from time import monotonic
        from . import output
        rows = self.six_cases()
        case = rows[0]['case']
        ids = rows[0]['ledger']['endpoints']
        table = {ids[a]['sha256']:v for a,v in {'00':.25,'11':.5,'01':.4375,'10':.3125}.items()}
        self.assertEqual(len(table),4)

        def scoring(z,x):
            return dict(metrics(z,x),lpips=table.get(trajectory.sha(z),.25))

        x = torch.linspace(-.5,.5,3*96**2).reshape(1,3,96,96)
        config = lambda c:runtime.p0.config(c['task'],size=96)
        with patch.object(runtime,'sampler',config),patch.object(runtime.p0,'metrics',scoring):
            args,d = fixture(self.home/'positive',case,self.args[1],x,None)
            warm = study.analyze(*args,{})
            (d/'K0.pt').write_bytes(b'broken')
            start = monotonic()
            cold = study.analyze(*args,{})
            cold['wall_seconds'] = monotonic()-start
        self.assertTrue(warm['history_defined'])
        self.assertFalse(cold['history_eligible'])
        self.assertFalse(cold['history_defined'])
        self.assertIn('Missing verified original K0',cold['history_issues'])
        self.assertIn('Damaged K0.pt',str(cold['ledger']['source']['reasons']))
        for key in ('endpoints','prefix','adam','steps','y','standard_noise'):
            self.assertEqual(warm['ledger'][key],cold['ledger'][key])
        self.assertEqual(warm['effects'],cold['effects'])
        for row,source,cost in ((warm,'prefix',96),(cold,'cold',366)):
            self.assertEqual(row['ledger']['source']['path'],source)
            self.assertEqual(row['ledger']['total']['forwards'],cost)
            self.assertTrue(row['current_paired'] and row['current_defined'])
            self.assertEqual(row['effects']['G'],.25)
            long = row['effects']['windows']['15']
            self.assertTrue(long['joint'])
            for side in ('inject','remove'):
                self.assertEqual(long[side]['delta'],.1875)
                self.assertEqual(long[side]['ratio'],.75)
                self.assertTrue(long[side]['majority'])
        rows[0] = cold
        files = output.summarize(rows,'a'*40,sum(r['wall_seconds'] for r in rows))
        stats = json.loads(files['statistics.json'])
        self.assertEqual(stats['observed']['forwards'],846)
        self.assertEqual(stats['observed']['optimizer_backward_completed'],21)
        sr = stats['cells']['super_resolution']
        self.assertEqual([sr[k] for k in output.FLAGS],[3,1,2,0])
        self.assertEqual(sr['current_hits']['15'],dict(inject=1,remove=1,joint=1))
        self.assertEqual(sr['history_hits']['15'],dict(inject=0,remove=0,joint=0))
        self.assertEqual(stats['cells']['motion_deblur']['current_defined'],0)
        table = list(csv.DictReader(io.StringIO(files['paired_per_image.csv'].decode())))
        self.assertEqual(len(table),48)
        for r in table[:8]:
            self.assertEqual(r['source'],'cold')
            self.assertEqual([r[k] for k in output.FLAGS],['True','True','False','False'])
            self.assertEqual(r['current_undefined'],'')
            self.assertIn('Missing verified original K0',r['history_issues'])
            self.assertEqual((r['G'],r['joint_15']),('0.25','True'))
            for side in ('inject','remove'):
                self.assertEqual((r[side+'_delta_15'],r[side+'_ratio_15']),('0.1875','0.75'))
        summary = files['SUMMARY.txt'].decode()
        self.assertIn('current_paired=3/3 current_defined=1/3 history_eligible=2/3 history_defined=0/3',summary)
        self.assertIn('inject=+0.1875 ratio=0.75 hit=True',summary)
        self.assertIn('remove=+0.1875 ratio=0.75 hit=True sign_vs_G=True | joint=True',summary)
        self.assertIn('Missing verified original K0',summary)
        # A corrupted innovation is a current pairing failure even on an otherwise valid cold row.
        with patch.dict(cold['ledger']['steps']['01_2'][0],innovation='mismatch'):
            with self.assertRaisesRegex(ValueError,'Fork mismatch'):
                output.summarize(rows,'a'*40,0.)


class Rules(TestCase):
    @staticmethod
    def values(gap,inject,remove):
        q = {a:0. for a in trajectory.ARMS}
        q.update({'11':gap,'01':inject,'10':gap-remove,'10_1':gap,'10_2':gap})
        return q

    def test_reproduction_envelope(self):
        x = torch.ones(10,dtype=torch.float32)
        y = {'00':x,'11':x}
        saved = {'outputs':{'K0':x,'B':x}}
        frozen = {'endpoints':{k:runtime.p0.tensor_id(x) for k in ('K0','B')}}
        for factor,failed in ((0.,False),(.5,False),(2.,True)):
            y['11'] = x+factor*runtime.p0.SR_PAIR_RTOL
            checks,issues = study.constraints(y,saved,frozen)
            self.assertEqual(bool(issues),failed)
            self.assertEqual(checks['11']['bitwise'],factor==0.)
            self.assertTrue(checks['00']['bitwise'])

    def test_archives(self):
        fixed,frozen = evidence.archive()
        self.assertEqual(len(frozen),6)
        self.assertEqual(set(fixed['cases']),set(frozen))
        for a in frozen.values():
            self.assertEqual(set(a['innovations']),{'999','518','24','0'})

    def test_unpooled_hits(self):
        from .output import rollup
        rows = []
        for i,(gap,left,right) in enumerate(((.25,.25,.125),(.25,0.,.25),(-.25,.25,.25))):
            e = rules.effects(self.values(gap,left,right))
            rows.append(dict(key=str(i),current_paired=True,current_defined=not e['undefined'],
                             history_eligible=i!=0,history_defined=i!=0 and not e['undefined'],
                             effects=e,terminal={k:{} for k in trajectory.ARMS}))
        counts = rollup(rows)
        self.assertEqual(counts['current_defined'],2)
        self.assertEqual(counts['current_undefined'],['2'])
        self.assertEqual(counts['current_hits']['15'],dict(inject=1,remove=1,joint=0))

        self.assertEqual(counts['history_hits']['15'],dict(inject=0,remove=1,joint=0))

    def test_boundaries(self):
        for g in (-.125,0.,1e-6,1e-5):
            out = rules.effects(self.values(g,.125,-.125))
            self.assertTrue(out['undefined'])
            for w in out['windows'].values():
                self.assertIsNone(w['joint'])
                self.assertIsNone(w['inject']['ratio'])
            self.assertEqual(out['windows']['15']['remove']['delta'],g-(g+.125))
        for inject,remove,a,b in ((.125,.125,False,False),(.126,.125,True,False),
                                  (-.125,.25,False,True),(.25,.14,True,True)):
            w = rules.effects(self.values(.25,inject,remove))['windows']['15']
            self.assertEqual(w['joint'],a and b)
            self.assertEqual(w['inject']['majority'],a)
            self.assertEqual(w['remove']['majority'],b)
            self.assertEqual(w['inject']['ratio'],inject/.25)
        with self.assertRaisesRegex(ValueError,'Missing terminal'):
            rules.effects({'00':.25,'11':.5})

    def test_separation(self):
        q = self.values(.25,.25,.25)
        early = {a:{t:{'lpips':x} for t in (95,48)} for a,x in q.items()}
        self.assertTrue(rules.separation(early,rules.effects(q))['consistent_with_accumulation'])
        self.assertFalse(rules.separation(early,rules.effects(dict(q,**{'01_1':.125})))
                         ['consistent_with_accumulation'])
        self.assertFalse(rules.separation(early,rules.effects(dict(q,**{'01_2':-.25})))
                         ['consistent_with_accumulation'])
        for t in (95,48):
            early['11'][t]['lpips'] = 0.
        self.assertFalse(rules.separation(early,rules.effects(q))['consistent_with_accumulation'])
