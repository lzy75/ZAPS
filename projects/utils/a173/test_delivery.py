"""Only local bare repositories and process doubles. Never contact GitHub."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from . import sync, records
from . import __main__ as cli
from .plan import HERE, PROJECTS, CARD, digest
from .test_records import PIN


def executable(path, text):
    path.write_text('#!/bin/bash\nset -eu\n'+text)
    path.chmod(0o755)
    return str(path)


class Shell(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='a173 shell ')
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.env = {**os.environ, 'HOME':temp.name, 'PATH':temp.name+':'+os.environ['PATH'],
                    'A173_PYTHON':str(self.dir/'fake-python'), 'A173_OUTPUT':str(self.dir/'out')}
        for k in ('A173_RESUME','A173_BATCH','A173_GPU'):
            self.env.pop(k, None)
        self.draft = (HERE/'terminal_v1.draft').read_text().replace('RELEASE_SHA_40_HEX_REQUIRED',PIN)
        (self.dir/'ZAPS').mkdir()
        self.calls = self.dir/'called'
        executable(self.dir/'flock','exit 0')
        executable(self.dir/'git', r"""
echo "$*" >> "$HOME/git.log"
case "$1" in
 fetch) [[ "$2" == ssh://git@ssh.github.com:443/lzy75/ZAPS ]] || exit 93
        exit "${FAIL_FETCH:-0}";;
 cat-file) [[ "$3" == "$TEST_PIN:projects/run_a173.sh" ]] || exit 94
           cat "$TEST_SCRIPT";;
 rev-parse) if [[ "$2" == --show-toplevel ]]; then pwd; else echo "$TEST_PIN"; fi;;
 worktree) [[ "$4" == --detach && "$6" == "$TEST_PIN" ]] || exit 95
           mkdir "$5";;
 symbolic-ref) exit 1;;
 status) exit 0;;
 *) exit 89;;
esac
""")
        executable(self.dir/'fake-python',r"""
[[ "$1" == -u && "$2" == -m && "$3" == utils.a173 && "$5" == "$TEST_PIN" ]]
[[ "$9" == "$CUDA_VISIBLE_DEVICES" && "$PWD" == */checkout ]]
echo "${11} $9" >> "$HOME/called"
exit "${FAIL_SAMPLE:-0}"
""")
        self.env.update(TEST_PIN=PIN, TEST_SCRIPT=str(PROJECTS/'run_a173.sh'))

    def launch(self, **kwargs):
        return subprocess.run(['bash'],input=self.draft,env=dict(self.env,**kwargs),
                              capture_output=True,text=True)

    def test_lines_quoting_and_default(self):
        lengths = list(map(len,self.draft.splitlines()))
        self.assertTrue(3 <= len(lengths) <= 5 and max(lengths)<=65)
        subprocess.run(['bash','-n'],input=self.draft,text=True,check=True)
        result = self.launch()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.calls.read_text(),'P0 1\n')

    def test_fetch_failure_ends_before_launch(self):
        result = self.launch(FAIL_FETCH='42')
        self.assertEqual(result.returncode,42)
        self.assertFalse(self.calls.exists())
        self.assertNotIn('cat-file',(self.dir/'git.log').read_text())

    def test_queue_failure_is_not_hidden_by_tee(self):
        for code in [9,75]:
            result = self.launch(A173_GPU='3',A173_BATCH='all',FAIL_SAMPLE=str(code))
            self.assertEqual(result.returncode,code,result.stderr)
            self.assertEqual(self.calls.read_text(),'P0 3\n')
            self.calls.unlink()

    def test_process_status_survives_double_failure(self):
        executable(self.dir/'tee','cat >/dev/null; exit 18')
        self.assertEqual(self.launch(FAIL_SAMPLE='9').returncode,9)
        self.assertEqual(self.launch().returncode,18)

    def test_batch_order_and_overrides(self):
        result = self.launch(A173_GPU='0',A173_BATCH='all')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.calls.read_text().splitlines(),['P0 0','P1P 0','P1D 0','P2 0','P3 0'])

    def test_cannot_switch_standalone_to_queue(self):
        self.assertEqual(self.launch(A173_BATCH='P3').returncode,0)
        run = next((self.dir/'out').iterdir())
        self.assertEqual(self.launch(A173_BATCH='all',A173_RESUME=run.name).returncode,65)
        self.assertEqual(self.calls.read_text(),'P3 1\n')

    def test_unsafe_gpu_and_resume_rejected(self):
        for kwargs in (dict(A173_GPU='0;exit'), dict(A173_RESUME='../path-traversal')):
            self.assertNotEqual(self.launch(**kwargs).returncode,0)
        self.assertFalse(self.calls.exists())


class Transport(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.remote = self.root/'remote.git'
        self.seed = self.root/'seed'
        self.origin = self.remote.as_uri()
        self.git('init','--quiet','--bare',str(self.remote))
        self.git('init','--quiet',str(self.seed))
        self.advance('other.txt','preserved')
        self.prefix = 'synced_results/diag_a173_thesis20/job-P0'
        self.files = {'SUMMARY.txt':b'ok', 'representative/sample.png':b'png'}

    def git(self,*args):
        return subprocess.check_output(['git','-c','user.name=Fixture','-c','user.email=test@localhost',
            '-c','core.hooksPath=/dev/null',*args],env=sync.environment(None),text=True).strip()

    def advance(self,path,text):
        (self.seed/path).write_text(text)
        self.git('-C',str(self.seed),'add',path)
        self.git('-C',str(self.seed),'commit','-qm','other result')
        self.git('-C',str(self.seed),'push','-q',self.origin,'HEAD:'+sync.REF)

    def attempt(self, files, factory=sync.Git):
        with TemporaryDirectory() as directory:
            return sync.attempt(factory(directory,None),self.origin,self.prefix,files)

    def test_only_public_outputs_reach_remote_tree(self):
        from .test_records import Synthetic
        from .plan import matrix
        run = self.root/'runfixture-P1P'
        run.mkdir()
        with redirect_stdout(io.StringIO()), patch.object(sync, 'ROUTES', (('local', self.origin, None),)):
            records.run(run, 'P1P', Synthetic())
            sync.publish(run, 'P1P', PIN)
            sync.publish(run, 'P1P', PIN)
        prefix = 'synced_results/diag_a173_thesis20/'+run.name+'/'
        files = self.git('-C',str(self.remote),'ls-tree','-r','--name-only',sync.REF).splitlines()
        expected = {'statistics.json','paired_per_image.csv','SUMMARY.txt'}
        expected.update('representative/'+c['key']+'_'+arm+'.png'
                        for c in matrix('P1P') if c['representative'] for arm in c['arms'])
        self.assertEqual(set(files), {'other.txt'} | {prefix+k for k in expected})
        self.assertEqual(len(expected),13)
        self.assertTrue((run/'publish/records.json').is_file())

    def test_fast_forward_and_collision(self):
        tip = self.attempt(self.files)
        self.assertEqual(tip,self.attempt(self.files))
        self.assertEqual(self.git('-C',str(self.remote),'show',tip+':other.txt'),'preserved')
        with self.assertRaisesRegex(ValueError,'occupied'):
            self.attempt({'SUMMARY.txt':b'different'})
        self.assertEqual(self.git('-C',str(self.remote),'rev-parse',sync.REF),tip)

    def test_concurrent_writer_nonfastforward_rebuild(self):
        advance = self.advance
        class Race(sync.Git):
            def __call__(self,*args,**kwargs):
                if args[0]=='push':
                    advance('new.txt','another worker')
                return super().__call__(*args,**kwargs)
        with self.assertRaises(sync.TransportError):
            self.attempt(self.files,Race)
        tip = self.attempt(self.files)
        self.assertEqual(self.git('-C',str(self.remote),'show',tip+':new.txt'),'another worker')

    def test_local_proxy_cleanup_and_routes(self):
        with patch.dict(os.environ,{'https_proxy':'fake','HTTP_PROXY':'fake','ALL_PROXY':'fake'}):
            for name,url,port in sync.ROUTES:
                env = sync.environment(port)
                self.assertFalse(any(k.lower().endswith('_proxy') for k in env))
                self.assertEqual(env['GIT_CONFIG_VALUE_1'],'HTTP/1.1')
                if port:
                    self.assertIn('-p '+str(port),env['GIT_SSH_COMMAND'])
            self.assertEqual(os.environ['HTTP_PROXY'],'fake')
        self.assertEqual([t[0] for t in sync.ROUTES],['ssh22','ssh443','https'])

    def test_fake_ssh_receives_no_proxy_or_interactive_prompt(self):
        executable(self.root/'ssh', r"""
if env | grep -qi '^[A-Za-z_]*_proxy='; then exit 70; fi
echo "$*" >> "$TEST_SSH_LOG"
exit 12
""")
        capture = self.root/'ssh.log'
        with patch.dict(os.environ,dict(PATH=str(self.root)+':'+os.environ['PATH'],
                        HTTP_PROXY='fake',TEST_SSH_LOG=str(capture))):
            for port in (22,443):
                # Only the local double is executed. The hostname is deliberately invalid.
                env = sync.environment(port)
                cmd = env['GIT_SSH_COMMAND'].split()
                cmd[0] = str(self.root/'ssh')
                result = subprocess.run([*cmd,'fixture.invalid'],env=env)
                self.assertEqual(result.returncode,12)
        a,b = capture.read_text().splitlines()
        self.assertIn('BatchMode=yes',a)
        self.assertIn('-p 22',a)
        self.assertIn('-p 443',b)
        self.assertIn('HostName=ssh.github.com',b)

    def test_bounded_retries(self):
        seen = []
        class Dead:
            def __init__(self,path,port):
                seen.append(port)
            def __call__(self,*args):
                raise sync.TransportError('fixture')
        with patch.object(sync,'verified',return_value={}),redirect_stdout(io.StringIO()):
            with self.assertRaises(sync.TransportError):
                sync.publish(self.root,'P0',PIN,git_factory=Dead,wait=lambda _:None)
        self.assertEqual(seen,[22,443,None]*2)

    def test_sync_failure_preserves_experiment(self):
        (self.root/'publish').mkdir()
        (self.root/'publish/SUMMARY.txt').write_text('fixture only')
        records.save(self.root/'identity.json',dict(pin=PIN,batch='P0',card_sha256=digest(CARD)))
        records.save(self.root/'status.json',dict(status='complete'))
        with patch.object(cli,'approved'),patch.object(cli,'verified'), \
             patch.object(cli,'publish',side_effect=sync.TransportError('fixture')), \
             patch.object(cli.traceback,'print_exc'),redirect_stdout(io.StringIO()):
            self.assertEqual(cli.dispatch(SimpleNamespace(root=self.root,batch='P0',pin=PIN)),75)
        self.assertEqual(records.read(self.root/'status.json')['status'],'complete')
