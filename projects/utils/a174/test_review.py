"""Regressions for independent_review_v1 R1–R4. All nonlocal actions are doubles."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from utils.a173 import sync
from . import __main__ as cli, device, guard, run, sampling, test_paths as original, transport
from .plan import CARD, matrix

GPU1 = 'GPU-00000000-0000-0000-0000-000000000001'
GPU2 = 'GPU-00000000-0000-0000-0000-000000000002'


def snapshot(root):
    return {p.relative_to(root).as_posix():
            os.readlink(p) if p.is_symlink() else sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            for p in root.rglob('*')}


class Evidence(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        top = Path(temp.name).resolve()
        self.root = top/'fixture-run'/'fixture-run-screen'
        self.root.mkdir(parents=True)
        self.args = SimpleNamespace(root=self.root,gpu='cpu',pin=original.PIN)
        self.marker = self.root/'identity.json'
        guard.save(self.marker,guard.identity(self.root,self.args.pin,'cpu',cli.digest(CARD)))
        # All 20 rows use synthetic ledgers. The ordinary 32² sampler is exercised by test_paths.
        self.engine = original.Fixture(top/'missing')
        self.engine.is_parent = False
        self.engine.key = 'no-network'
        self.directory = self.root/'cases'/matrix()[0]['key']
        self.pub = self.root/'publish'
        self.state = self.root/'status.json'

    def dispatch(self, failure=False):
        out = io.StringIO()
        with patch.object(cli,'Production',return_value=self.engine),patch.object(cli.approval,'verify'), \
             patch.object(cli,'publish') as transfer, redirect_stdout(out):
            if failure:
                with self.assertRaises((ValueError,OSError)):
                    cli.dispatch(self.args)
                transfer.assert_not_called()
                self.assertNotIn('A174 complete',out.getvalue())
            else:
                self.assertEqual(cli.dispatch(self.args),0)
                transfer.assert_called_once()

    def test_drift_during_sampling_prevents_first_seal(self):
        real = original.Fixture.__call__
        directory = self.directory
        def corrupt(engine,c,folder):
            if c['key']==matrix()[1]['key']:
                first = directory/cli.read(directory/'completed.json')['attempt']
                (first/'B.pt').write_bytes(b'short')
                guard.save(first/'load.json',[dict(gpu_uuid='cpu',foreign_pids=[111])])
            return real(engine,c,folder)
        with patch.object(original.Fixture,'__call__',corrupt):
            self.dispatch(True)
        self.assertEqual(cli.read(self.state)['status'],'failed')
        self.assertFalse(self.pub.exists())
        self.assertEqual(len(self.engine.calls),20)
        before = snapshot(self.root)
        self.dispatch(True)
        self.assertEqual(snapshot(self.root),before)
        self.assertEqual(len(self.engine.calls),20)

    def test_sealed_and_complete_reread_all_artifacts_without_sampling(self):
        self.dispatch()
        marker = self.directory/'completed.json'
        folder = self.directory/cli.read(marker)['attempt']
        files = [marker,folder/'paired.json']+[folder/k for k in original.records.artifacts(matrix()[0])]
        for status in ('sealed','complete'):
            guard.save(self.state,dict(cli.read(self.state),status=status))
            for path in files:
                with self.subTest(status=status,path=path.name):
                    data = path.read_bytes()
                    path.write_bytes(b'{}' if path.suffix=='.json' else b'damaged')
                    before = snapshot(self.root)
                    self.dispatch(True)
                    self.assertEqual(before,snapshot(self.root))
                    path.write_bytes(data)
            marker.rename(self.directory/'absent')
            self.dispatch(True)
            (self.directory/'absent').rename(marker)
            self.assertEqual(len(self.engine.calls),20)
            self.assertEqual(cli.read(self.state)['status'],status)
        guard.save(self.state,dict(cli.read(self.state),status='sealed'))
        self.dispatch()
        self.assertTrue(cli.read(self.state)['recovered'])
        self.assertEqual(len(self.engine.calls),20)

    def test_recompute_load_and_match_saved_record(self):
        self.dispatch()
        marker = self.directory/'completed.json'
        folder = self.directory/cli.read(marker)['attempt']
        config = cli.read(self.pub/'resolved_config.json')
        prior = cli.read(folder/'paired.json')
        for uuid,pids in [('cpu',[100]),('other',[])]:
            guard.save(folder/'load.json',[dict(gpu_uuid=uuid,foreign_pids=pids)])
            changed = cli.read(folder/'paired.json')
            changed['artifacts']['load.json'] = cli.digest(folder/'load.json')
            guard.save(folder/'paired.json',changed)
            guard.save(marker,dict(attempt=folder.name,sha256=cli.digest(folder/'paired.json')))
            with self.assertRaisesRegex(ValueError,'Clock evidence'):
                run.completed(self.root,matrix()[0],config)
            with self.assertRaisesRegex(ValueError,'record changed'):
                run.completed(self.root,matrix()[0],config,prior)
            self.dispatch(True)

    def test_no_identity_no_writes_and_no_links(self):
        saved = self.marker.read_bytes()
        self.marker.unlink()
        before = snapshot(self.root)
        self.dispatch(True)
        self.assertEqual(snapshot(self.root),before)
        self.marker.write_bytes(saved)
        self.dispatch()
        summary = self.pub/'SUMMARY.txt'
        data = summary.read_bytes()
        for name in ('.lock','sync.json.tmp','status.json.tmp','sync.json'):
            path = self.root/name
            path.symlink_to(summary)
            before = snapshot(self.root)
            self.dispatch(True)
            self.assertEqual(snapshot(self.root),before)
            self.assertEqual(data,summary.read_bytes())
            path.unlink()
        other = self.root.parent/'other'
        self.directory.rename(other)
        self.directory.symlink_to(other,target_is_directory=True)
        self.dispatch(True)
        self.assertEqual(data,summary.read_bytes())

    def test_unique_atomic_save_ignores_legacy_tmp(self):
        summary = self.root/'SUMMARY.txt'
        summary.write_text('original')
        (self.root/'sync.json.tmp').symlink_to(summary)
        guard.save(self.root/'sync.json',dict(status='pending'))
        self.assertEqual(summary.read_text(),'original')
        self.assertEqual(cli.read(self.root/'sync.json'),dict(status='pending'))
        os.link(summary,self.root/'status.json')
        with self.assertRaises(ValueError):
            guard.save(self.root/'status.json',{})
        self.assertEqual(summary.read_text(),'original')


class Endpoint(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        self.path = self.home/'test.git'
        self.path.mkdir()
        self.config = self.home/'.gitconfig'
        env = patch.dict(os.environ,{'HOME':temp.name,'XDG_CONFIG_HOME':temp.name})
        env.start()
        self.addCleanup(env.stop)
        self.config.write_text('[protocol]\n allow = never\n')
        self.git = transport.Git(self.path,22)
        self.git('init','--bare','--quiet')

    def test_rewrites_refused_before_any_transport(self):
        # No mirror is created. Both target strings are inert, with network commands intercepted.
        real = sync.Git.__call__
        def offline(git,*args,**kw):
            self.assertNotIn(args[0],('fetch','push'))
            return real(git,*args,**kw)
        for protocol,port in [(sync.REMOTE,22),(sync.REMOTE,443),(sync.TLS,None)]:
            for rule in ('insteadOf','pushInsteadOf'):
                self.config.write_text('[url "file:///unreachable/"]\n '+rule+' = '+protocol+'\n')
                git = transport.Git(self.path,port)
                git('init','--bare','--quiet')
                with self.subTest(port=port,rule=rule),patch.object(sync.Git,'__call__',offline):
                    for op in ('fetch','push'):
                        with self.assertRaisesRegex(sync.TransportError,'rewrite'):
                            git(op,'--quiet',protocol,sync.REF)
                    with self.assertRaisesRegex(sync.TransportError,'repository'):
                        git('push','--quiet','file:///unreachable/',sync.REF)

    def test_ssh_mapping_and_https_proxy(self):
        for port,host in [(22,'github.com'),(443,'ssh.github.com')]:
            git = transport.Git(self.path,port)
            real = subprocess.run
            for target in ['different.invalid',host]:
                def simulated(args,**kwargs):
                    if args[0]=='ssh':
                        self.assertIn('-G',args)
                        return SimpleNamespace(stdout=f'user git\nhostname {target}\nport {port}\n')
                    self.assertNotIn('fetch',args)
                    self.assertNotIn('push',args)
                    return real(args,**kwargs)
                with patch.object(subprocess,'run',simulated):
                    if target!=host:
                        with self.assertRaisesRegex(sync.TransportError,'SSH'):
                            git('fetch','--quiet',sync.REMOTE,sync.REF)
                    else:
                        git.check()
        self.config.write_text('[http "https://github.com/"]\n proxy = http://blocked.invalid\n version = HTTP/2\n')
        git = transport.Git(self.path,None)
        git('init','--bare','--quiet')
        git.check()


class Binding(TestCase):
    def bind(self,selected,uuid,inventory=None):
        rows = inventory or [dict(index='1',uuid=GPU1),dict(index='4',uuid=GPU2)]
        with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=selected), \
             patch.object(device.inventory,'gpu_inventory',return_value=rows), \
             patch.object(device.torch.cuda,'is_available',return_value=True), \
             patch.object(device.torch.cuda,'device_count',return_value=1), \
             patch.object(device.torch.cuda,'get_device_properties',
                          return_value=SimpleNamespace(uuid=uuid,name='same model')):
            return device.bind(selected)

    def test_default_override_mismatch_and_duplicates(self):
        self.assertEqual(self.bind('1',GPU1[4:])['uuid'],GPU1)
        self.assertEqual(self.bind('4',GPU2)['uuid'],GPU2)
        self.assertEqual(self.bind(GPU2,GPU2)['index'],'4')
        with self.assertRaisesRegex(ValueError,'Torch'):
            self.bind('1',GPU2)
        with self.assertRaises(ValueError):
            self.bind('1','')
        with self.assertRaises(ValueError):
            self.bind('1',GPU1,[dict(index='1',uuid=GPU1)]*2)
        self.assertFalse(device.proven(dict(device=dict(uuid=GPU1))))
        self.assertFalse(device.proven(dict(device=dict(uuid=GPU1),device_binding=self.bind('4',GPU2))))

    def test_older_torch_driver_uuid_or_refuse(self):
        import ctypes
        class Driver:
            def cuDeviceGet(self,device,ordinal):
                device._obj.value = ordinal
                return 0
            def cuDeviceGetUuid(self,raw,device):
                raw._obj[15] = 1
                return device.value
        with patch.object(ctypes,'CDLL',return_value=Driver()):
            self.assertEqual(self.bind('1',None)['uuid'],GPU1)
            with self.assertRaisesRegex(ValueError,'Torch'):
                self.bind('4',None)
        with patch.object(ctypes,'CDLL',side_effect=OSError('driver missing')):
            with self.assertRaises(OSError):
                self.bind('1',None)

    def test_wrong_card_rejected_before_parent_writes_or_sampling(self):
        with TemporaryDirectory() as tmp,patch.object(device,'bind',side_effect=ValueError('UUID')), \
             patch.object(sampling.old.Production,'qualify') as old,patch.object(sampling,'attempt') as sample:
            root = Path(tmp).resolve()
            engine = sampling.Production(root,original.PIN,'1')
            with self.assertRaisesRegex(ValueError,'UUID'):
                engine.qualify(matrix())
            with self.assertRaisesRegex(ValueError,'UUID'):
                run.execute(root,engine)
            with patch.object(device,'bind',return_value=dict(uuid=GPU2)), \
                 self.assertRaisesRegex(ValueError,'Resume GPU'):
                engine.preflight(dict(device_binding=dict(uuid=GPU1)))
            old.assert_not_called()
            sample.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))
