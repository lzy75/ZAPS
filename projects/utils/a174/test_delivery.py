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
from . import __main__ as cli, guard, report, transport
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
        for name in ('a174.sh','projects/run_a174.sh',guard.CARD_PATH,'projects/utils/a174/guard.py'):
            (self.server/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(PROJECTS.parent/name,self.server/name)
        self.git('-C', self.server,'add','.')
        self.git('-C', self.server,'commit','-qm','release')
        self.pin = self.git('-C',self.server,'rev-parse','HEAD')
        self.env.update(TEST_PIN=self.pin,FAKE_SERVER=self.server.as_uri())
        self.draft = (Path(__file__).with_name('terminal_v1.draft')).read_text().replace(
            'RELEASE_SHA_40_HEX_REQUIRED',self.pin)
        legacy.executable(self.home/'flock','[[ "$*" == "-n 9" ]]')
        legacy.executable(self.home/'curl',r"""
[[ $# == 6 && $1 == -q && $2 == -fx && -z $3 && $4 == -m90 && $5 == --http1.1 ]]
[[ $6 == "https://raw.githubusercontent.com/lzy75/ZAPS/$TEST_PIN/a174.sh" ]]
echo raw >> "$HOME/raw"
git -C "$HOME/fake server" show "$TEST_PIN:a174.sh"
if [[ -n ${ALTER_RAW:-} ]]; then echo 'exit 33'; fi
""")
        legacy.executable(self.home/'timeout',r"""
url=https://github.com/lzy75/ZAPS
[[ $1 == 2m && $2 == git && $GIT_ALLOW_PROTOCOL == https && $GIT_TERMINAL_PROMPT == 0 ]]
[[ $# == 15 && "${11}" == fetch && "${12}" == --no-write-fetch-head && "${13}" == --no-tags ]]
[[ "${14}" == "$url" && "${15}" == "$TEST_PIN" ]]
[[ $(git "${@:3:8}" ls-remote --get-url "$url") == "$url" ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.proxy "$url") == "" ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.version "$url") == HTTP/1.1 ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.followRedirects "$url") == false ]]
echo fetch >> "$HOME/fetches"
export GIT_ALLOW_PROTOCOL=file
exec git "${@:3:11}" "$FAKE_SERVER" "$TEST_PIN"
""")
        if sys.platform=='darwin':
            legacy.executable(self.home/'sha1sum','LC_ALL=C exec shasum -a 1')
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
        (self.repo/'old').write_text('unchanged')
        self.git('-C',self.repo,'add','old')
        self.git('-C',self.repo,'commit','-qm','original')
        self.git('-C',self.repo,'remote','add','origin','file:///offline')
        self.git('-C',self.repo,'config','http.https://github.com/.proxy','http://blocked.invalid')
        self.git('-C',self.repo,'config','http.https://github.com/.version','HTTP/2')
        self.git('-C',self.repo,'config','http.https://github.com/.followRedirects','true')
        (self.repo/'old').write_text('local change')
        (self.repo/'untracked').write_text('untracked')
        fetch = self.repo/'.git/FETCH_HEAD'
        fetch.write_bytes(b'previous fetch\n')
        before = self.git('-C',self.repo,'status','--porcelain')
        head = self.git('-C',self.repo,'rev-parse','HEAD')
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
        self.assertEqual((self.home/'raw').read_text(),'raw\n')
        self.assertFalse((self.home/'.gitconfig').exists())
        self.assertEqual(self.git('-C',self.repo,'status','--porcelain'),before)
        self.assertEqual(self.git('-C',self.repo,'rev-parse','HEAD'),head)
        self.assertEqual(self.git('-C',self.repo,'remote','get-url','origin'),'file:///offline')
        self.assertEqual(fetch.read_bytes(),b'previous fetch\n')

    def test_untrusted_bootstrap_and_rewritten_source_stop_before_transport(self):
        self.assertNotEqual(self.launch(ALTER_RAW='1').returncode,0)
        self.assertFalse((self.home/'fetches').exists())
        self.git('-C',self.repo,'config','url.https://mirror.invalid/readonly.insteadOf',
                 'https://github.com/lzy75/ZAPS')
        result = self.launch(HTTPS_PROXY='http://blocked.invalid')
        self.assertEqual(result.returncode,65,result.stderr)
        self.assertIn('refused rewritten source',result.stderr)
        self.assertFalse((self.home/'fetches').exists())
        self.assertFalse(self.calls.exists())
        self.assertFalse((self.home/'runs').exists())
        self.assertFalse((self.repo/'.git/FETCH_HEAD').exists())

    def test_invalid_resume_cannot_write_or_create_checkout(self):
        from .test_review import snapshot
        runs = self.home/'runs'
        folder = runs/'unrelated-run'
        folder.mkdir(parents=True)
        (folder/'.queue.lock').write_text('preserve this lock')
        (folder/'notes').write_text('unrelated')
        before = snapshot(folder)
        self.assertNotEqual(self.launch(A174_RESUME=folder.name).returncode,0)
        self.assertEqual(before,snapshot(folder))
        self.assertFalse(self.calls.exists())
        self.assertEqual(self.launch().returncode,0)
        run = next(p for p in runs.iterdir() if p!=folder)
        root = run/(run.name+'-screen')
        marker = root/'identity.json'
        identity = cli.read(marker)
        def rejected(**kwargs):
            before = snapshot(run)
            self.assertNotEqual(self.launch(A174_RESUME=run.name,**kwargs).returncode,0)
            self.assertEqual(snapshot(run),before)
            self.assertEqual(self.calls.read_text(),'1\n')
        rejected(A174_GPU='4')
        for key in ('pin','run','gpu','card_sha256','experiment'):
            guard.save(marker,dict(identity,**{key:'wrong'}))
            rejected()
        guard.save(marker,identity)
        (root/'publish').mkdir()
        summary = root/'publish/SUMMARY.txt'
        summary.write_text('keep this summary')
        for link in [run/'.queue.lock',root/'.lock',root/'sync.json.tmp']:
            link.symlink_to(summary)
            rejected()
            link.unlink()
        (root/'logs').rename(self.home/'outside')
        (root/'logs').symlink_to(self.home/'outside',target_is_directory=True)
        outside = snapshot(self.home/'outside')
        rejected()
        self.assertEqual(snapshot(self.home/'outside'),outside)
        self.assertEqual(summary.read_text(),'keep this summary')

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
        self.root = Path(d.name).resolve()/'aaaaaaaa'/'aaaaaaaa-screen'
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
        cli.save(self.root/'identity.json',guard.identity(self.root,self.args.pin,'1',cli.digest(cli.CARD)))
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

    def test_failure_after_print_never_overwrites_summary(self):
        summary = self.root/'publish/SUMMARY.txt'
        state = (self.root/'status.json').read_bytes()
        out, err, ports = io.StringIO(),io.StringIO(),[]
        def fail(git,*args):
            self.assertTrue(out.getvalue().startswith(self.text))
            if not ports:
                (self.root/'sync.json.tmp').symlink_to(summary)
            ports.append(git.port)
            raise sync.TransportError('offline')
        with patch.object(cli.approval,'verify'),patch.object(cli.run,'verified',return_value=self.manifest), \
             patch.object(sync,'attempt',fail),redirect_stdout(out),redirect_stderr(err):
            self.assertEqual(cli.dispatch(self.args),0)
        self.assertEqual(ports,[22,443,None])
        self.assertIn('WARNING',err.getvalue())
        self.assertEqual(cli.read(self.root/'sync.json')['status'],'pending')
        self.assertEqual((self.root/'status.json').read_bytes(),state)
        self.assertEqual(summary.read_bytes(),self.text.encode())

    def test_real_bare_result_branch_and_idempotence(self):
        home = self.root.parent.parent
        local = patch.dict(os.environ,dict(HOME=str(home),XDG_CONFIG_HOME=str(home)))
        local.start()
        self.addCleanup(local.stop)
        server = legacy.Transport('test_fast_forward_and_collision')
        server.setUp()
        self.addCleanup(server.doCleanups)
        server.git('-C',server.remote,'config','uploadpack.allowFilter','true')
        real = subprocess.run
        def offline(argv,**kwargs):
            if argv[0]=='ssh':
                self.assertIn('-G',argv)
                return SimpleNamespace(stdout='user git\nhostname github.com\nport 22\n')
            if 'fetch' in argv or 'push' in argv:
                self.assertIn('a174check',argv)
                kwargs['env'] = dict(kwargs['env'],GIT_ALLOW_PROTOCOL='file')
            return real(argv,**kwargs)
        with patch.object(transport,'ROUTES',(('fixture',server.origin,22),)), \
             patch.object(sync,'REMOTE',server.origin),patch.object(subprocess,'run',offline), \
             redirect_stdout(io.StringIO()):
            cli.publish(self.root,self.manifest)
            tip = server.git('-C',server.remote,'rev-parse',sync.REF)
            cli.publish(self.root,self.manifest)
            changed = b'new summary\n'
            (self.root/'publish/SUMMARY.txt').write_bytes(changed)
            self.manifest['SUMMARY.txt'] = sha256(changed).hexdigest()
            with self.assertRaisesRegex(ValueError,'occupied'):
                cli.publish(self.root,self.manifest)
            self.assertEqual(server.git('-C',server.remote,'rev-parse',sync.REF),tip)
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
