"""Constrain the A173 fast-forward transport before each fetch and push."""
import shlex
import subprocess

from utils.a173 import sync

ROUTES = (('ssh22',sync.REMOTE,22), ('ssh443',sync.REMOTE,443), ('https',sync.TLS,None))


class Git(sync.Git):
    def __init__(self, directory, port):
        super().__init__(directory,port)
        self.port = port
        self.url = sync.REMOTE if port else sync.TLS
        self.env.update(GIT_ALLOW_PROTOCOL='ssh' if port else 'https',GIT_NO_LAZY_FETCH='1',
                        GIT_CONFIG_COUNT='5', GIT_CONFIG_KEY_4='http.followRedirects',
                        GIT_CONFIG_VALUE_4='false')
        if port:
            # Retain the user's IdentityFile/agent and host key verification.
            self.env['GIT_SSH_VARIANT'] = 'ssh'
            self.env['GIT_SSH_COMMAND'] += (' -o ControlMaster=no -o ControlPath=none'
                ' -o CanonicalizeHostname=no -o ClearAllForwardings=yes -o PermitLocalCommand=no')

    def check(self):
        # Both checks expand the user's actual Git rules without opening a connection.
        keys = super().__call__('config','--name-only','--get-regexp',r'^remote\.a174check\.').splitlines()
        # Git itself records these two keys after the first blobless fetch.
        allowed = {'remote.a174check.url','remote.a174check.promisor','remote.a174check.partialclonefilter'}
        if keys.count('remote.a174check.url')!=1 or not set(keys)<=allowed:
            raise sync.TransportError('Unexpected Git remote options')
        for mode in ((),('--push',)):
            actual = super().__call__('remote','get-url',*mode,'--all','a174check')
            if actual != self.url:
                raise sync.TransportError('Unexpected Git endpoint rewrite')
        if not self.port:
            for key, value in (('http.proxy',''),('http.version','HTTP/1.1'),
                               ('http.followRedirects','false')):
                if super().__call__('config','--get-urlmatch',key,self.url) != value:
                    raise sync.TransportError('Unexpected HTTPS route')
            return
        command = shlex.split(self.env['GIT_SSH_COMMAND'])
        try:
            result = subprocess.run([*command,'-G','git@github.com'],env=self.env,cwd=self.cwd,
                                    capture_output=True,timeout=10,text=True,check=True)
        except (OSError,subprocess.SubprocessError):
            raise sync.TransportError('Unable to verify SSH route') from None
        settings = dict(line.split(' ',1) for line in result.stdout.splitlines() if ' ' in line)
        host = 'ssh.github.com' if self.port==443 else 'github.com'
        if (settings.get('hostname')!=host or settings.get('port')!=str(self.port) or
                settings.get('user')!='git' or any(settings.get(k,'none')!='none'
                for k in ('proxycommand','proxyjump','controlpath'))):
            raise sync.TransportError('Unexpected SSH route')

    def __call__(self,*args,data=None):
        if args[0]=='init':
            super().__call__(*args,'--template=',data=data)
            # Older Git only recognises get-url remotes defined in the local config.
            return super().__call__('config','--local','remote.a174check.url',self.url)
        if args[0]=='write-tree':
            # Unchanged objects belong to the fetched tree. Do not trigger a lazy
            # network read of historical results in this local plumbing command.
            args = (*args,'--missing-ok')
        if args[0] in ('fetch','push'):
            if args[-2]!=self.url:
                raise sync.TransportError('Unexpected repository')
            self.check()
            # Use the identical checked remote, avoiding a second literal-URL lookup.
            args = (*args[:-2],'a174check',args[-1])
        return super().__call__(*args,data=data)
