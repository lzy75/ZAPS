"""Synthetic records, no sampler or production transport required."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import plan as p, records as rec, stats, sync
from .__main__ import approved

PIN = 'c'*40


def counts(f,v,b):
    return dict(forwards=f, forward_attempts=f, optimizer_backward_completed=b,
                optimizer_backward_attempts=b,input_vjp_attempts=v,input_vjp_completed=v,input_jvp_attempts=0)


class Synthetic:
    def __init__(self, fail=None):
        self.calls, self.fail = 0, fail

    def qualify(self, cases):
        return dict(code=dict(commit=PIN), cases=cases, card_sha256=p.digest(p.CARD))

    def __call__(self, c, folder):
        self.calls += 1
        if self.calls == self.fail:
            raise RuntimeError('interrupted')
        for name in rec.artifacts(c):
            file = folder/name
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(b'fixture data')
        y = p.identity(c['key'])
        observation = dict(y=dict(sha256=y),standard_noise=dict(sha256=p.identity(c['image_id'])),
            observed_noise_rms=c['sigma'],effective_measurements=99,
            mask=dict(sha256='f'*64) if c['task']=='inpainting' else None)
        pairing = dict(entry='observed', suffix_rng_by_arm={k:dict(matched=True) for k in c['arms']})
        pairing.update({k:'same' for k in rec.link.RNG})
        f,v,b = p.BUDGETS[c['host']]
        prefix = dict(seconds=5.,counts=counts(270,0,9)) if b else None
        est = dict(value=.101) if 'MAD' in c['arms'] else None
        arms = {}
        for j, name in enumerate(c['arms']):
            arms[name] = dict(psnr=23+j/7, ssim=.9, lpips=.1, physical_rmse=.04,
                updates=0, observation_sha256=y,pairing_sha256=p.identity(pairing),
                counts=counts(30,0,1) if b else counts(f,v,b), seconds=6., suffix_seconds=1.,
                sigma_hat=p.sigma_used(name,c['sigma'],est))
        return dict(status='complete', pairing=pairing, observation=observation, prefix=prefix,
                    arms=arms,mad=est,timing_status='fixture')


class Inference(TestCase):
    def test_ties_zeros_and_exact_p(self):
        self.assertEqual(stats.signed_rank([0]*20)['p'],1)
        self.assertIsNone(stats.signed_rank([0]*20)['rank_biserial'])
        self.assertEqual(stats.signed_rank([1]*20)['p'],2**-19)
        self.assertEqual(stats.signed_rank([1,-1,0])['p'],1)
        self.assertEqual(stats.signed_rank([-1,1,2,0])['Wplus'],4.5)
        from scipy.stats import wilcoxon
        sample = [i*(-1 if i%3==0 else 1) for i in range(1,21)]
        self.assertEqual(stats.signed_rank(sample)['p'],wilcoxon(sample,method='exact').pvalue)

    def test_holm_unsorted(self):
        x = [dict(p=v) for v in [.8,.03,.01,.02]]
        stats.holm(x)
        self.assertEqual([r['p_holm'] for r in x],[.8,.06,.04,.06])

    def test_pending_card_blocks_dispatch(self):
        with patch('utils.a173.__main__.CARD') as card:
            card.read_text.return_value = '测测独立初评｜待评\n鞭鞭方向把控｜待评'
            with self.assertRaises(ValueError):
                approved()


class Records(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine = Synthetic(fail=2)

    def run_fixture(self):
        with redirect_stdout(io.StringIO()):
            rec.run(self.root, 'P2', self.engine)

    def test_interruption_resume_seal_and_one_row(self):
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_fixture()
        self.assertFalse((self.root/'publish').exists())
        self.assertEqual(rec.read(self.root/'status.json')['status'],'failed')
        self.run_fixture()
        self.assertEqual(self.engine.calls,81)
        self.assertEqual(len(list(self.root.glob('cases/*/*/failure.json'))),1)
        pub = self.root/'publish'
        files = sync.verified(self.root,'P2',PIN)
        self.assertEqual(len((pub/'paired_per_image.csv').read_text().splitlines()),81)
        self.assertNotIn('logs', files)
        stats = rec.read(pub/'statistics.json')
        self.assertEqual(len(stats['costs']['retries']),1)
        self.assertGreater(stats['costs']['retry_wall_seconds_lower_bound'],0.)
        self.assertEqual(stats['costs']['success_sampling_seconds'],800.)
        self.assertEqual(stats['actual']['actual_F'],33600)
        self.assertEqual(len(stats['cells']),4)
        self.assertEqual(next(iter(stats['cells'].values()))['comparisons']['K1-K0']['psnr_test']['family_size'],16)
        (pub/'paired_per_image.csv').write_text('edited')
        with self.assertRaises(ValueError):
            sync.verified(self.root,'P2',PIN)

    def test_changed_tensor_cannot_be_skipped(self):
        with self.assertRaises(RuntimeError):
            self.run_fixture()
        next(self.root.glob('cases/*/*/observation.pt')).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError,'Artifact drift'):
            self.run_fixture()
        self.assertEqual(self.engine.calls,2)

    def test_wrong_arm_or_measurement_or_cost_rejected(self):
        c = next(p.matrix('P0'))
        row = self.engine(c,self.root)
        row.update(case=c,protocol='locked')
        for field, change in [('observation_sha256','f'*64),('sigma_hat',.12),
                              ('counts',counts(29,0,1)), ('psnr',float('nan'))]:
            variant = deepcopy(row)
            variant['arms']['K1'][field] = change
            with self.assertRaises(ValueError):
                rec.validate(variant,c,'locked')
        row['arms'].pop('K0')
        with self.assertRaises(ValueError):
            rec.validate(row,c,'locked')

    def test_missing_duplicate_or_reordered_rejected(self):
        cases = list(p.matrix('P0'))
        for invalid in [cases[:-1],cases+[cases[0]],cases[::-1]]:
            with self.assertRaisesRegex(ValueError,'reordered'):
                rec.complete([dict(case=c) for c in invalid],cases,'x')

    def test_center_link_rejects_noise_drift(self):
        run = self.root/'fixture'
        pub = run/'fixture-P0'/'publish'
        cfg = dict(code={'commit':PIN}, checkpoints={'ffhq':'sha'},
                   dependency=dict(mode='linked', parent='fixture-P0', manifest='seal', records='digest', csv='csv'),
                   assets={}, controllers={}, **{k:'locked' for k in (
                   'manifest_sha256','card_sha256','model_library','versions',
                   'device','kernel','metrics','precision')})
        make = Synthetic()
        with patch.object(rec,'artifacts',return_value=[]):
            center = {c['key']:dict(make(c,self.root),case=c) for c in p.matrix('P0')}
            rows = [dict(make(c,self.root), case=c) for c in p.matrix('P2')]
        for row in [*center.values(),*rows]:
            c = row['case']
            cfg['assets'][c['dataset']+'_'+c['image_id']] = c['image_sha256']
            cfg['controllers'][c['cell']] = c['dataset']
        rec.save(pub/'records.json',center)
        rec.save(pub/'resolved_config.json',cfg)
        with patch.object(sync,'verified',return_value={'records.json':'digest','manifest.json':'seal','paired_per_image.csv':'csv'}):
            result = rec.center_evidence(run/'fixture-P2',cfg,rows)
            self.assertEqual(len(result['pointers']),80)
            rows[5]['observation']['standard_noise']['sha256'] = 'a'*64
            with self.assertRaisesRegex(ValueError,'Noise comparison drift'):
                rec.center_evidence(run/'fixture-P2',cfg,rows)
            cfg['checkpoints']['imagenet'] = 'image-sha'
            sample = deepcopy(center['imagenet_zaps_gaussian_deblur_n050_00000'])
            for k in ('entry_cpu_rng','entry_cuda_rng','initial_noise','final_cpu_rng','final_cuda_rng'):
                sample['pairing'][k] = 'same'
            center[sample['case']['key']] = deepcopy(sample)
            rec.save(pub/'records.json',center)
            rec.save(pub/'resolved_config.json',cfg)
            sample['case']['batch'] = 'P3'
            result = rec.center_evidence(run/'fixture-P3',cfg,[sample])
            self.assertEqual(result['status'],'verified')
            sample['arms']['K0']['psnr'] += .01
            with self.assertRaisesRegex(ValueError,'shared control metric'):
                rec.center_evidence(run/'fixture-P3',cfg,[sample])

    def test_all_batch_sizes_and_multiplicity(self):
        for batch, family in zip(p.BATCHES,[24,6,6,16,32]):
            cases = list(p.matrix(batch))
            fake = Synthetic()
            with patch.object(rec,'artifacts',return_value=[]):
                rows = [dict(fake(c,self.root), case=c,protocol='x') for c in cases]
            result = rec.complete(rows,cases,'x')
            for cell in result['cells'].values():
                for diff in cell['comparisons'].values():
                    self.assertEqual(diff['psnr_test']['family_size'],family)
