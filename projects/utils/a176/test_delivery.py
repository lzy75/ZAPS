"""Offline Git, network doubles, sealed output, and no admission on an unsigned card."""
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from pathlib import Path
import io
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from utils.a173 import sync
from utils.a173.test_delivery import executable
from utils.a173.plan import PROJECTS
from . import __main__ as cli, evidence, output


class Drafts(TestCase):
    def git(self,*args):
        return subprocess.check_output(['git','-c','user.name=A176 fixture','-c','user.email=fixture@localhost',
            '-c','core.hooksPath=/dev/null',*args],env=self.env,text=True).strip()

    def setUp(self):
        tmp = TemporaryDirectory(prefix='a176 local fixture ')
        self.addCleanup(tmp.cleanup)
        h = self.h = Path(tmp.name).resolve()
        repo = self.repo = h/'ZAPS'
        server = self.server = h/'server'
        self.env = {k:v for k,v in os.environ.items() if not k.startswith(('A17','GIT_'))}
        self.env.update(HOME=str(h),GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='/dev/null',
            PATH=str(h)+':'+self.env['PATH'],GIT_ALLOW_PROTOCOL='file',
            A176_OUTPUT=str(h/'runs'),A176_PYTHON=str(h/'stop'))
        self.git('init','-q',server)
        (server/'base').write_text('existing')
        self.git('-C',server,'add','base')
        self.git('-C',server,'commit','-qm','fixture parent')
        base = self.git('-C',server,'rev-parse','HEAD')
        self.git('clone','--no-local','--quiet',server.as_uri(),repo)
        (server/'projects').mkdir()
        shutil.copyfile(PROJECTS/'run_a176.sh',server/'projects/run_a176.sh')
        self.git('-C',server,'add','.')
        self.git('-C',server,'commit','-qm','fixture release')
        pin = self.git('-C',server,'rev-parse','HEAD')
        bundle = self.bundle = h/'A176-offline.bundle'
        self.git('-C',server,'bundle','create',bundle,'HEAD','^'+base)
        self.env.update(TEST_PIN=pin,SERVER=server.as_uri())
        self.drafts = {}
        for name in ['https','offline']:
            script = Path(__file__).with_name(name+'_v1.draft').read_text()
            script = script.replace('SIGNED_A176_PIN',pin).replace(
                'SIGNED_BUNDLE_SHA256',sha256(bundle.read_bytes()).hexdigest())
            subprocess.run(['bash','-n'],input=script,text=True,check=True)
            self.assertIn(len(script.splitlines()),range(3,6))
            self.drafts[name] = script
        executable(h/'flock','[[ "$*" == "-n 9" ]]')
        if sys.platform=='darwin':
            executable(h/'realpath','[[ $1 == -m && $2 == -- ]]; echo "$3"')
            executable(h/'sha256sum','LC_ALL=C exec shasum -a 256 "$@"')
        executable(h/'timeout',r"""
url=https://github.com/lzy75/ZAPS.git
[[ $1 == 180 && $2 == git && $GIT_ALLOW_PROTOCOL == https && $GIT_TERMINAL_PROMPT == 0 ]]
[[ $# == 15 && ${11} == fetch && ${12} == --no-write-fetch-head && ${13} == --no-tags ]]
[[ ${14} == "$url" && ${15} == "$TEST_PIN" && -z "${HTTPS_PROXY:-}" ]]
[[ $(git "${@:3:8}" ls-remote --get-url "$url") == "$url" ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.proxy "$url") == "" ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.version "$url") == HTTP/1.1 ]]
[[ $(git "${@:3:8}" config --get-urlmatch http.followRedirects "$url") == false ]]
echo fetch >> "$HOME/online"
if [[ -n "${FAIL:-}" ]]; then exit 55; fi
export GIT_ALLOW_PROTOCOL=file
exec git "${@:3:11}" "$SERVER" "$TEST_PIN"
""")
        executable(h/'stop',r"""
[[ "$*" == "-u -m utils.a176 --pin $TEST_PIN --root "* && $9 == "$CUDA_VISIBLE_DEVICES" ]]
[[ $(git rev-parse HEAD) == "$TEST_PIN" && "$PWD" == */checkout && -d "$7" ]]
if git symbolic-ref -q HEAD; then exit 90; fi
[[ "$A173_IMAGENET_CHECKPOINT" == /home/lzy/dps/models/imagenet256_dps.pt ]]
echo "$9" >> "$HOME/calls"
exit 79
""")
        (repo/'base').write_text('uncommitted')
        (repo/'.git/FETCH_HEAD').write_text('preserve')

    def launch(self,name,**kw):
        def before():
            r = self.repo
            return (self.git('-C',r,'show-ref'),self.git('-C',r,'rev-parse','HEAD'),
                    *((r/p).read_bytes() for p in ('base','.git/FETCH_HEAD','.git/config','.git/index')))
        prior = before()
        result = subprocess.run(['bash'],input=self.drafts[name],text=True,capture_output=True,
                                env=dict(self.env,**kw),timeout=60)
        self.assertEqual(prior,before())
        return result

    def test_ordinary_https_missing_cache_and_failure(self):
        self.assertEqual(self.launch('https',FAIL='1').returncode,55)
        self.assertFalse((self.h/'calls').exists())
        for env in ({'HTTPS_PROXY':'invalid'},{'A176_GPU':'4'}):
            r = self.launch('https',**env)
            self.assertEqual(r.returncode,79,r.stderr)
        self.assertEqual((self.h/'online').read_text(),'fetch\nfetch\n')
        self.assertEqual((self.h/'calls').read_text(),'1\n4\n')

    def test_offline_and_damage(self):
        good = self.bundle.read_bytes()
        self.bundle.write_bytes(b'truncated')
        self.assertNotEqual(self.launch('offline').returncode,0)
        self.assertFalse((self.h/'calls').exists())
        self.bundle.write_bytes(good)
        for name in ('offline','https','offline'):
            r = self.launch(name)
            self.assertEqual(r.returncode,79,r.stderr)
        self.assertFalse((self.h/'online').exists())
        self.assertEqual((self.h/'calls').read_text(),'1\n'*3)
        self.bundle.write_bytes(good[:-1])
        self.assertNotEqual(self.launch('offline').returncode,0)
        self.assertEqual((self.h/'calls').read_text(),'1\n'*3)

    def test_rewrite_refused_and_parent_protected(self):
        self.git('-C',self.repo,'config','url.https://example.invalid/.insteadOf','https://github.com/')
        self.assertNotEqual(self.launch('https').returncode,0)
        self.assertFalse((self.h/'online').exists())
        for n in ('diag_a175_sr_mechanism','diag_a174_cond_gaussian','diag_a173_thesis20'):
            p = self.h/n/'bad'
            self.assertEqual(self.launch('offline',A176_OUTPUT=str(p)).returncode,64)
            self.assertFalse(p.exists())


class Delivery(TestCase):
    def test_order_and_warning(self):
        for ok in (None,443,22,'none'):
            with TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                files = {k:b'this is the FULL summary\n' for k in output.PRODUCTS}
                out,err,ports = io.StringIO(),io.StringIO(),[]
                def attempt(git,url,prefix,data):
                    self.assertTrue(out.getvalue().startswith(files['SUMMARY.txt'].decode()))
                    self.assertEqual(files,data)
                    self.assertEqual(prefix,'synced_results/diag_a176_suffix/'+root.name)
                    self.assertEqual(git.url,url)
                    self.assertEqual(git.env['GIT_CONFIG_VALUE_3'],'HTTP/1.1')
                    ports.append(git.port)
                    if git.port!=ok:
                        raise sync.TransportError('offline')
                    return 'f'*40
                with redirect_stdout(out),redirect_stderr(err),patch.object(sync,'attempt',attempt):
                    output.finish(root,files)
                self.assertEqual(ports,[None,443,22][:1 if ok is None else 2 if ok==443 else 3])
                self.assertEqual('WARNING' in err.getvalue(),ok=='none')
                self.assertEqual((root/'publish/SUMMARY.txt').read_bytes(),files['SUMMARY.txt'])
                self.assertEqual(evidence.read(root/'sync.json')['status'],'pending' if ok=='none' else 'verified')

    def test_unsigned_or_failed_run_never_transfers(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()/'fixture0'
            root = folder/'fixture0-suffix'
            root.mkdir(parents=True)
            args = SimpleNamespace(root=root,pin='a'*40,gpu='1')
            unsigned = folder/'draft'
            unsigned.write_text('draft\n## 本轮复评签批\n')
            with patch.object(cli,'REPO',folder/'checkout'),patch.object(evidence,'CARD',unsigned), \
                 patch.object(cli,'execute',side_effect=RuntimeError('stub failure')) as run, \
                 patch.object(output,'publish') as transfer:
                with self.assertRaisesRegex(ValueError,'exactly two'):
                    cli.dispatch(args)
                run.assert_not_called()
                with patch.object(cli.approval,'verify'),patch.object(cli.approval,'git',return_value=evidence.PIN.encode()):
                    with self.assertRaisesRegex(RuntimeError,'stub failure'):
                        cli.dispatch(args)
                self.assertTrue((root/'failure.json').exists())
                transfer.assert_not_called()
