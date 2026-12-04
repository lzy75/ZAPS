"""Local CPU gates: archive, native adapters, accounting and failure records."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch
from PIL import Image

from utils import a161_p1_protocol as protocol
from utils import diag_a161_p1_deblur_depth as run


class DepthP1Tests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_archive_and_scope_budgets(self):
        for preset,(host,arms) in protocol.PRESETS.items():
            evidence,cells = protocol.archive_cells(preset)
            self.assertTrue(all(proof['pairs']==0 for proof in evidence['cells'].values()))
            self.assertEqual([cell['protocol']['task'] for cell in cells],list(protocol.TASKS))
            self.assertTrue(all(cell['arms']==list(arms) for cell in cells))
            window = cells[0]['protocol']['positions']
            self.assertEqual(window,list(range(90,-1,-10)) if host=='pigdm' else list(range(99,-1,-1)))
            self.assertEqual(protocol.expected_budget(host,arms)['formal'],
                             dict(pigdm=10000,dps=100000,**{'pigdm-k1':4000})[preset])
            self.assertEqual(protocol.expected_budget(host,arms)['additional_replay'],200 if preset=='pigdm-k1' else 0)

    def test_real_cpu_adapter_and_operator_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory)/'00020.png'
            Image.new('RGB',(256,256),(78,125,161)).save(image)
            for preset in ('pigdm','dps'):
                _,cells = protocol.archive_cells(preset)
                for item in cells:
                    cfg = item['protocol']
                    host,task = cfg['host'],cfg['task']
                    self.assertIn('adapter',protocol.adapter_gate(host,cfg))
                    source = dict(item['cases'][0],image=str(image))
                    kernel = None
                    if task=='motion_deblur':
                        import numpy as np
                        kernel = np.zeros((61,61),dtype=np.float32)
                        kernel[30,30:34] = (.1,.3,.4,.2)
                    op = protocol.a154.parent.operator(host,source,'cpu',kernel)
                    truth = protocol.truth(host,image)
                    rng = torch.Generator().manual_seed(source['measurement_seed'])
                    y = op.H(truth)+.05*torch.randn(truth.shape,generator=rng)
                    gate = protocol.adjoint_and_observation(cfg,source,kernel,'cpu',y)
                    self.assertLessEqual(gate['adjoint_error'],2e-5)
                    self.assertEqual(gate['physical_vjp'],0)

    def test_pigdm_scalar_and_k1_full_native_cpu_schedule(self):
        _,cells = protocol.archive_cells('pigdm-k1')
        entry = cells[0]
        cfg = dict(entry['protocol'],arms=entry['arms'])
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory)/'observation.pt'
            torch.save(dict(mask=None,y=torch.zeros(1,3,256,256)),file)
            ref = protocol.asset(file)
            case = dict(entry['cases'][0],observation=ref,observation_sha256=ref['sha256'])
            from modules.wavelet import OrthogonalDWT2D
            wave = OrthogonalDWT2D(wave='db4',level=3)
            class TinyScore(torch.nn.Module):
                def forward(self,x,_t):
                    return .03*x
            class Model:
                device='cpu'
                model=TinyScore()
            scalar, direction = {},{}
            with patch.object(torch.Tensor,'cuda',lambda tensor:tensor):
                run.native_arm(cfg,case,Model(),wave,None,'SCALAR',scalar)
                _,_,physical = run.native_arm(cfg,case,Model(),wave,None,'K1',direction)
            self.assertEqual(scalar['late_entry'],direction['late_entry'])
            self.assertEqual(scalar['pairing'],direction['pairing'])
            self.assertEqual([row['t'] for row in physical],cfg['positions'])
            self.assertEqual(direction['counts']['score_vjp_completed'],100)
            self.assertGreater(direction['accepted_steps'],0)
            self.assertEqual(direction['counts']['physical_vjp'],0)

    def test_replay_uses_paired_quality_tolerances_and_keeps_provenance(self):
        _,cells = protocol.archive_cells('pigdm-k1')
        case = cells[0]['cases'][0]
        ref = case['metrics']['SCALAR']
        close = run.replay_drift(dict(host='pigdm',arms=['SCALAR','K1']),case,'SCALAR',
                                 dict(ref,raw_mse=ref['raw_mse']+1e-6))
        self.assertTrue(close['metric_pass'])
        self.assertTrue(close['counts_as_formal'])
        self.assertIsNone(close['same_historical_entry_rng'])
        self.assertFalse(close['historical_quality_reused'])
        far = run.replay_drift(dict(host='pigdm',arms=['SCALAR','K1']),case,'SCALAR',
                               dict(ref,raw_mse=ref['raw_mse']+3e-6))
        self.assertFalse(far['metric_pass'])

    def test_failure_summary_retains_formal_and_replay_attempts(self):
        _,cells = protocol.archive_cells('pigdm-k1')
        case = cells[0]['cases'][0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = dict(preset='pigdm-k1',operation='sample',cell='pigdm_gaussian_deblur',
                case=case['key'],arm='K8',attempts=[
                    dict(status='failed',case=case,cell='pigdm_gaussian_deblur',replay=[],
                         arms=dict(SCALAR=dict(use='formal',counts=dict(forwards=100)),
                                   K8=dict(use='replay_only',counts=dict(forward_attempts=9,forwards=8))))])
            run.emit(root,{},state,{},'failed','synthetic failed replay')
            row = protocol.io.read(root/'SUMMARY.txt')
            self.assertEqual(row['status'],'failed')
            self.assertEqual(row['active_arm'],'K8')
            self.assertEqual(row['attempted_cost']['formal']['forwards'],100)
            self.assertEqual(row['attempted_cost']['replay_only']['forward_attempts'],9)
