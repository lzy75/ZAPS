"""Use temporary Git repositories only. No live transport, install, GPU or global config."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from utils.a173 import sync, test_delivery as legacy
from utils.a173.plan import PROJECTS
from . import __main__ as cli, report
from .plan import ARMS, CLEAR, matrix


class Shell(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix='a174 source with spaces ')
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.repo, self.server = self.home/'ZAPS', self.home/'fake server'
        self.calls = self.home/'calls'
        self.env = {k:v for k,v in os.environ.items() if not k.startswith(('A174_','GIT_'))}
        self.env.update(HOME=str(self.home),PATH=str(self.home)+':'+self.env['PATH'],
                        GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_NOSYSTEM='1',
                        A174_OUTPUT=str(self.home/'runs'),A174_PYTHON=str(self.home/'fake-python'))
        self.git('init','-q',self.repo)
        self.git('init','-q',self.server)
        (self.server/'projects').mkdir()
        shutil.copyfile(PROJECTS/'run_a174.sh',self.server/'projects/run_a174.sh')
        self.git('-C', self.server,'add','.')
        self.git('-C', self.server,'commit','-qm','release')
        self.pin = self.git('-C',self.server,'rev-parse','HEAD')
        self.env.update(TEST_PIN=self.pin,GIT_CONFIG_COUNT='1',
            GIT_CONFIG_KEY_0='url.'+self.server.as_uri()+'.insteadOf',
            GIT_CONFIG_VALUE_0='https://github.com/lzy75/ZAPS')
        self.draft = (Path(__file__).with_name('terminal_v1.draft')).read_text().replace(
            'RELEASE_SHA_40_HEX_REQUIRED',self.pin)
        legacy.executable(self.home/'flock','[[ "$*" == "-n 9" ]]')
        legacy.executable(self.home/'timeout',r"""
[[ $1 == 2m && "$*" == *http.version=HTTP/1.1* && "$*" == *"http.proxy="* ]]
echo fetch >> "$HOME/fetches"
shift
exec "$@"
""")
        if sys.platform=='darwin':
            legacy.executable(self.home/'realpath',r"""[[ $1 == -m && $2 == -- ]]; echo "$3" """)
        legacy.executable(self.home/'fake-python',r"""
[[ $1 == -u && $2 == -m && $3 == utils.a174 && $5 == "$TEST_PIN" && $9 == "$CUDA_VISIBLE_DEVICES" ]]
[[ $(git rev-parse HEAD) == "$TEST_PIN" && "$PWD" == */checkout && -d "$7/logs" ]]
if git symbolic-ref -q HEAD; then exit 90; fi
[[ "$PYTHONPATH" == "$PWD/projects:$PWD:$HOME/ZAPS"* ]]
echo "$9" >> "$HOME/calls"
echo "full log"
exit "${SAMPLE_EXIT:-0}"
""")

    def git(self, *args):
        return subprocess.check_output(['git','-c','user.name=Fixture','-c','user.email=test@localhost',
            '-c','core.hooksPath=/dev/null',*args],text=True,env=self.env).strip()

    def launch(self, **kwargs):
        return subprocess.run(['bash'],input=self.draft,env=dict(self.env,**kwargs),
                              capture_output=True,text=True,timeout=30)

    def test_exact_four_lines_online_then_offline_cached(self):
        lengths = list(map(len,self.draft.splitlines()))
        self.assertEqual(len(lengths),4)
        self.assertLessEqual(max(lengths),65)
        result = self.launch()
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.calls.read_text(),'1\n')
        self.assertEqual(next((self.home/'runs').glob('*/*/logs/attempt-*')).read_text(),'full log\n')
        self.server.rename(self.home/'offline')
        run = next((self.home/'runs').iterdir()).name
        result = self.launch(A174_RESUME=run)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(self.launch(A174_GPU='3').returncode,0)
        self.assertEqual(self.calls.read_text(),'1\n1\n3\n')
        self.assertEqual((self.home/'fetches').read_text(),'fetch\n')
        self.assertFalse((self.home/'.gitconfig').exists())
        self.assertEqual(self.git('-C',self.repo,'status','--porcelain'),'')

    def test_offline_uncached_or_wrong_source(self):
        self.server.rename(self.home/'offline')
        self.assertNotEqual(self.launch().returncode,0)
        self.repo.rename(self.home/'missing')
        self.assertNotEqual(self.launch().returncode,0)
        self.assertFalse(self.calls.exists())

    def test_pin_failure_bad_resume_and_sampler_status(self):
        self.assertNotEqual(self.launch(A174_GPU='3;exit').returncode,0)
        self.assertNotEqual(self.launch(A174_RESUME='../bad').returncode,0)
        self.assertFalse(self.calls.exists())
        self.assertEqual(self.launch(SAMPLE_EXIT='19').returncode,19)
        legacy.executable(self.home/'tee','cat >/dev/null; exit 18')
        self.assertEqual(self.launch(SAMPLE_EXIT='19').returncode,19)
        self.assertEqual(self.launch().returncode,18)
        self.draft = self.draft.replace(self.pin,'f'*40)
        self.assertNotEqual(self.launch().returncode,0)


class Transport(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)/'aaaaaaaa-screen'
        self.args = SimpleNamespace(root=self.root,pin='a'*40,gpu='1')
        self.manifest = {}
        self.text = 'complete summary\nlast line\n'
        self.files = ['SUMMARY.txt','statistics.json','paired_per_image.csv']
        self.files += ['representative/'+c['key']+'_'+a+'.png' for c in matrix()
                       if c['representative'] for a in ARMS]
        for k in self.files+['records.json','representative/GT.png']:
            p = self.root/'publish'/k
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_text(self.text)
            self.manifest[k] = sha256(p.read_bytes()).hexdigest()
        self.assertEqual(len(self.files),9)
        cli.save(self.root/'identity.json',dict(pin=self.args.pin,gpu='1',
            card_sha256=cli.digest(cli.CARD),experiment='A174'))
        cli.save(self.root/'status.json',dict(status='complete'))

    def test_unsigned_card_cannot_run(self):
        with self.assertRaises(ValueError):
            cli.dispatch(self.args)

    def test_order_proxy_timeout_warning_and_status(self):
        for success in (22,443,None,'none'):
            ports, out, err = [],io.StringIO(),io.StringIO()
            def transfer(git,url,prefix,files):
                self.assertIn(self.text,out.getvalue())
                self.assertEqual(set(files),set(self.files))
                env = git.env
                self.assertFalse(any(k.lower().endswith('_proxy') for k in env))
                self.assertEqual(env['GIT_CONFIG_VALUE_3'],'HTTP/1.1')
                command = env.get('GIT_SSH_COMMAND','')
                port = 443 if 'ssh.github.com' in command else (22 if command else None)
                ports.append(port)
                if port!=success:
                    raise sync.TransportError('offline')
                return 'f'*40
            with patch.dict(os.environ,dict(HTTPS_PROXY='fake',ALL_PROXY='fake',http_proxy='fake')), \
                 patch.object(cli.approval,'verify'), patch.object(cli.run,'verified',return_value=self.manifest), \
                 patch.object(sync,'attempt',transfer), redirect_stdout(out),redirect_stderr(err):
                self.assertEqual(cli.dispatch(self.args),0)
            self.assertEqual(ports,[22,443,None][:1 if success==22 else 2 if success==443 else 3])
            self.assertEqual('WARNING' in err.getvalue(),success=='none')
            if success=='none':
                self.assertIn(str(self.root/'publish'),err.getvalue())
        with patch.object(subprocess,'run',side_effect=subprocess.TimeoutExpired('git',180)) as invoked:
            with self.assertRaises(sync.TransportError):
                sync.Git(self.root,22)('fetch')
            self.assertEqual(invoked.call_args.kwargs['timeout'],180)

    def test_real_bare_result_branch_and_idempotence(self):
        server = legacy.Transport('test_fast_forward_and_collision')
        server.setUp()
        self.addCleanup(server.doCleanups)
        with patch.object(sync,'ROUTES',(('fixture',server.origin,None),)),redirect_stdout(io.StringIO()):
            cli.publish(self.root,self.manifest)
            cli.publish(self.root,self.manifest)
        names = server.git('-C',server.remote,'ls-tree','-r','--name-only',sync.REF).splitlines()
        prefix = 'synced_results/diag_a174_cond_gaussian/'+self.root.name+'/'
        self.assertEqual(set(names),{'other.txt'}|{prefix+k for k in self.files})


class Screen(TestCase):
    def test_frozen_panel(self):
        cases = matrix()
        self.assertEqual(len(cases),20)
        for c in cases:
            self.assertEqual(set(c['arms']),set(ARMS))
            self.assertEqual(c['seed'],1731000+int(c['image_id']))
            self.assertEqual(c['sigma'],.05)
            self.assertEqual(c['measurement_seed'],int(c['image_id'])+
                             (1000 if c['task']=='super_resolution' else 601000))

    def rows(self,task):
        result = []
        for c in matrix():
            if task != c['task']:
                continue
            row = dict(case=c, observation={'y':{'sha256':c['key']}},timing_status=CLEAR,
                       source={'clock_ok':True},arms={})
            for arm,x in zip(ARMS,[0.,1.,.8]):
                row['arms'][arm] = dict(psnr=x,ssim=.5+.01*x,lpips=.3-.02*x,
                    physical_rmse=.05,seconds=1.2 if arm=='B' else 1., suffix_seconds=.4)
            result.append(row)
        return result

    def test_sr_seven_wins_and_mean(self):
        task = 'super_resolution'
        rows = self.rows(task)
        for i,r in enumerate(rows):
            r['arms']['B'].update(psnr=.2 if i<7 else -.1,ssim=.5,lpips=.3)
        self.assertTrue(report.screen(task,rows)['passed'])
        rows[6]['arms']['B']['psnr'] = 0.
        self.assertFalse(report.screen(task,rows)['passed'])
        rows[0]['arms']['B']['psnr'] = 1.
        self.assertFalse(report.screen(task,rows)['passed'])

    def test_motion_gain_time_and_unqualified_clocks(self):
        task = 'motion_deblur'
        rows = self.rows(task)
        self.assertTrue(report.screen(task,rows)['passed'])
        for key,value in [('psnr',.799),('ssim',.5),('lpips',.3),('seconds',1.21)]:
            for r in rows:
                r['arms']['B'][key] = value
            self.assertFalse(report.screen(task,rows)['passed'])
            rows = self.rows(task)
        rows[0]['source']['clock_ok'] = False
        self.assertFalse(report.screen(task,rows)['passed'])
        rows[0].update(source={'clock_ok':True},timing_status='unknown')
        self.assertFalse(report.screen(task,rows)['passed'])
