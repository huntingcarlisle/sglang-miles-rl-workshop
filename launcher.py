"""Brev delivery wrapper; does not alter the course's training implementation."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
CONTENT = hashlib.sha256((HERE / 'runtime/runtime-manifest.json').read_bytes()).hexdigest()
MODULES = json.loads((HERE / 'runtime/ops/module-manifest.json').read_text())['modules']
SEEDS = {'learner/START_HERE.md': 'START_HERE.md', 'learner/reference': 'reference', 'configs': 'configs'}
for lesson in MODULES.values():
    SEEDS['learner/' + lesson['notebook']] = lesson['notebook']


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def load_release(path):
    release = json.loads(path.read_text())
    lab = release['lab_image']
    proxy = release['proxy_image']
    def pinned(value):
        return isinstance(value, str) and re.fullmatch(r'[^\s@]+@sha256:[0-9a-f]{64}', value)
    require(pinned(proxy) and (lab is None or pinned(lab)), 'Set registry images by digest.')
    return release, {'lab': lab or 'miles-workshop:' + CONTENT, 'proxy': proxy}


def run(argv, timeout=120, env=None):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
    require(result.returncode == 0,
            'Command failed (exit %s): %s. Inspect the host/container diagnostics.' %
            (result.returncode, ' '.join(argv[:2])))
    return result.stdout


def reject_links(root):
    require(not root.is_symlink(), 'Symlinked state is not supported.')
    require(not any(p.is_symlink() for p in root.parents), 'Symlinked state parent is not supported.')
    if root.exists():
        require(not any(p.is_symlink() for p in root.rglob('*')), 'Symlink inside persistent state refused.')


class Launch:
    def __init__(self, args):
        self.args = args
        self.release, self.images = load_release(args.release)
        self.state = args.state_dir.absolute()
        reject_links(self.state)
        self.state.mkdir(parents=True, exist_ok=True)
        self.project = 'miles-public-' + hashlib.sha256(str(self.state).encode()).hexdigest()[:10]
        self.env = dict(os.environ)
        self.compose = ['docker', 'compose', '--env-file', str(self.state/'empty.env'),
                        '-p', self.project, '-f', str(self.state/'compose.json')]

    def image(self, reference):
        if reference == self.images['lab'] and self.release['lab_image'] is None:
            subprocess.run(['docker', 'build', '--platform', 'linux/amd64', '-t', reference, str(HERE)], check=True)
        else:
            run(['docker', 'pull', reference], timeout=3600)
        info = json.loads(run(['docker', 'image', 'inspect', '--format', '{{json .}}', reference]))
        if '@sha256:' in reference:
            digest = reference.rsplit('@', 1)[1]
            require(any(x.rsplit('@', 1)[-1] == digest for x in info['RepoDigests']),
                    'Pulled image differs from the requested digest.')
        return info['Id']

    def check_state(self):
        marker = self.state/'state.json'
        if marker.exists():
            value = json.loads(marker.read_text())
            require(value == {'content_sha256': CONTENT, 'project': self.project},
                    'Saved state belongs to another content release. Export it and choose a new --state-dir.')
            for relative in SEEDS:
                require((self.state/relative).exists(), 'Persistent learner file missing: ' + relative)
            return True
        require(not any((self.state/name).exists() for name in ('learner', 'configs', 'artifacts')),
                'Unmarked learner files exist; refusing to replace them. Choose a new --state-dir.')
        return False

    def seed(self):
        staging = self.state / ('.seed-' + uuid.uuid4().hex)
        staging.mkdir()
        catalog = json.loads((HERE / 'runtime/ops/module-manifest.json').read_text())
        for name, expected in catalog.get('reference_files', {}).items():
            require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected,
                    'Reference data differs from the course manifest: ' + name)
        recordings = json.loads((HERE / 'reference/recordings.json').read_text())
        require(set(recordings) == {lesson['recorded'] for lesson in MODULES.values()},
                'Recorded notebook population differs from the course.')
        for lesson in MODULES.values():
            for name, expected in [(lesson['notebook'], catalog['files'][lesson['notebook']]),
                                   ('reference/' + lesson['recorded'], recordings[lesson['recorded']])]:
                require(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == expected,
                        'Module bytes differ from the published course: ' + name)
        for target, name in SEEDS.items():
            src = HERE / name
            dst = staging / target
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copyfile(src, dst)
        for part in ('learner', 'configs'):
            (staging / part).rename(self.state / part)
        (self.state / 'artifacts').mkdir()
        write_json(self.state / 'state.json', {'content_sha256': CONTENT, 'project': self.project})
        staging.rmdir()

    def config(self):
        mounts = [{'type': 'bind', 'source': str(self.state/relative), 'target': target}
                  for relative, target in [('artifacts', '/dli/task/artifacts'),
                                           ('configs', '/dli/task/configs'),
                                           ('learner', '/workspace/learner'),
                                           ('artifacts', '/workspace/learner/artifacts'),
                                           ('configs', '/workspace/learner/configs')]]
        mounts.append({'type': 'bind', 'source': str(HERE/'entrypoint.sh'),
                       'target': '/opt/workshop-delivery/entrypoint.sh', 'read_only': True})
        return {'services': {
            'lab': {'image': self.images['lab'], 'runtime': 'nvidia', 'init': True,
                    'shm_size': '16g', 'environment': ['JUPYTER_TOKEN'], 'volumes': mounts,
                    'entrypoint': ['/bin/bash', '/opt/workshop-delivery/entrypoint.sh'],
                    'labels': {'org.workshop.content': CONTENT}},
            'nginx': {'image': self.images['proxy'], 'depends_on': ['lab'],
                      'ports': [str(self.args.port) + ':80'],
                      'volumes': [{'type': 'bind', 'source': str(HERE/'nginx.conf'),
                                   'target': '/etc/nginx/nginx.conf', 'read_only': True}],
                      'labels': {'org.workshop.content': CONTENT}}}}

    def token(self):
        path = self.state/'jupyter-token'
        if not path.exists():
            with path.open('x') as stream:
                os.chmod(path, 0o600)
                stream.write(secrets.token_hex(32) + '\n')
        require(path.stat().st_mode & 0o077 == 0, 'Token file permissions must be 0600.')
        token = path.read_text().strip()
        require(bool(re.fullmatch(r'[0-9a-f]{64}', token)), 'Invalid local token file.')
        self.env['JUPYTER_TOKEN'] = token
        return token

    def container(self, service):
        cid = run(self.compose + ['ps', '-q', service], env=self.env).strip()
        require(bool(re.fullmatch(r'[0-9a-f]{12,64}', cid)), 'Expected one running container for ' + service)
        labels = json.loads(run(['docker', 'inspect', '--format', '{{json .Config.Labels}}', cid]))
        require(labels['com.docker.compose.project'] == self.project and
                labels['com.docker.compose.service'] == service and
                labels['org.workshop.content'] == CONTENT, 'Container ownership or content label differs.')
        return cid

    def ready(self, token, lab_id):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + self.args.ready_timeout
        while True:
            try:
                for endpoint in ('/api/status', '/api/kernelspecs', '/api/terminals'):
                    req = urllib.request.Request('http://127.0.0.1:%d%s' % (self.args.port, endpoint),
                                                 headers={'Authorization': 'token ' + token})
                    with opener.open(req, timeout=5) as response:
                        value = json.load(response)
                        if endpoint == '/api/kernelspecs':
                            require('python3' in value['kernelspecs'], 'Python kernel not registered.')
                break
            except (OSError, urllib.error.URLError):
                require(time.monotonic() < deadline,
                        'Jupyter readiness timed out. Containers and learner files are retained; use logs.')
                time.sleep(2)
        actual = json.loads(run(['docker', 'exec', lab_id, 'python3', '/dli/task/tools/runtime_identity.py']))
        require(actual['value'] == 'sha256:' + CONTENT, 'Running content differs from this release.')
        preflight = json.loads(run(['docker', 'exec', '-w', '/dli/task', lab_id,
                                   'python3', 'tools/preflight.py'], timeout=180))
        require(preflight['gpu_count'] == 1 and 'H100' in preflight['gpu'],
                'This delivery was prepared for one H100 GPU.')
        require(all(preflight['grader_controls'][key] == expected for key, expected in
                    [('correct_boxed', True), ('wrong_boxed', False), ('correct_unboxed', False)]),
                'Grader controls failed.')
        return actual

    def up(self):
        write_json(self.state/'ready.json', {'status': 'starting', 'token_recorded': False})
        try:
            self._up()
        except Exception as error:
            write_json(self.state/'ready.json', {'status': 'failed', 'error_type': type(error).__name__,
                                              'token_recorded': False})
            raise

    def _up(self):
        run(['docker', 'info'])
        run(['docker', 'compose', 'version'])
        already_seeded = self.check_state()
        observed = {k: self.image(v) for k, v in self.images.items()}
        identity = json.loads(run(['docker', 'run', '--rm', '--entrypoint', '/opt/sglang/bin/python3',
                                  self.images['lab'], '-B', '/dli/task/tools/runtime_identity.py']))
        require(identity['value'] == 'sha256:' + CONTENT, 'Image contains the wrong course revision.')
        if not already_seeded:
            self.seed()
        existing = run(['docker', 'ps', '-aq', '--filter',
                        'label=com.docker.compose.project=' + self.project]).split()
        for cid in existing:
            info = json.loads(run(['docker', 'inspect', '--format', '{{json .}}', cid]))
            labels = info['Config']['Labels']
            service = labels['com.docker.compose.service']
            require(service in ('lab', 'nginx') and labels.get('org.workshop.content') == CONTENT,
                    'Existing project contains a foreign container; refusing to replace it.')
            require(info['Image'] == observed['lab' if service == 'lab' else 'proxy'],
                    'Existing container uses another image; inspect it before replacement.')
        token = self.token()
        (self.state/'empty.env').touch()
        write_json(self.state/'compose.json', self.config())
        run(self.compose + ['up', '-d', '--no-build', '--pull', 'never'], timeout=300, env=self.env)
        lab = self.container('lab')
        self.container('nginx')
        actual = self.ready(token, lab)
        write_json(self.state/'ready.json', {'status': 'ready', 'at': dt.datetime.now(dt.timezone.utc).isoformat(),
                   'images': self.images, 'observed_image_ids': observed,
                   'runtime_identity': actual, 'port': self.args.port,
                   'checks': ['authenticated Jupyter API', 'Python kernel', 'Terminal API',
                              'runtime identity', 'GPU and grader preflight'], 'token_recorded': False})
        print('Ready. Open Brev port %d, then /lab. Paste the token from %s into the login form.' %
              (self.args.port, self.state/'jupyter-token'))
        print('Choose a module in START_HERE.md. Stop the Brev instance when finished; container shutdown alone does not end billing.')

    def down(self):
        require(self.check_state(), 'No initialized state exists.')
        self.token()
        require(json.loads((self.state/'compose.json').read_text()) == self.config(),
                'Saved Compose configuration differs; use the original port and release.')
        for cid in run(['docker', 'ps', '-aq', '--filter',
                        'label=com.docker.compose.project=' + self.project]).split():
            labels = json.loads(run(['docker', 'inspect', '--format', '{{json .Config.Labels}}', cid]))
            require(labels['com.docker.compose.project'] == self.project and
                    labels['com.docker.compose.service'] in ('lab', 'nginx') and
                    labels.get('org.workshop.content') == CONTENT,
                    'Foreign container in project; refusing cleanup.')
        run(self.compose + ['down'], timeout=120, env=self.env)
        print('Workshop containers stopped and removed; learner files retained. Stop the Brev instance to end compute billing.')

    def export(self):
        require(self.check_state(), 'No initialized state exists.')
        self.token()
        # A frozen export avoids an apparently valid archive while a job is writing.
        require(not run(self.compose + ['ps', '-q'], env=self.env).strip(),
                'Finish your jobs and run down before export, so the archive is a stable snapshot.')
        target = self.args.output or self.state.parent/('workshop-results-' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.tar.gz')
        target = target.absolute()
        require(not target.exists() and not target.is_relative_to(self.state), 'Export must be a new file outside persistent state.')
        reject_links(self.state)
        with tarfile.open(target, 'w:gz') as archive:
            for name in ('learner', 'configs', 'artifacts', 'state.json', 'ready.json'):
                require((self.state/name).exists(), 'Missing export member: ' + name)
                archive.add(self.state/name, arcname=name)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        print(json.dumps({'archive': str(target), 'sha256': digest, 'token_included': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('up', 'down', 'export'))
    parser.add_argument('--release', type=Path, default=HERE/'release.json')
    parser.add_argument('--state-dir', type=Path, default=HERE/'.workshop-state')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--ready-timeout', type=int, default=300)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(1024 <= args.port <= 65535 and 1 <= args.ready_timeout <= 900, 'Invalid port/readiness timeout.')
    launch = Launch(args)
    with (launch.state/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        getattr(launch, args.action)()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        raise SystemExit(str(error))
