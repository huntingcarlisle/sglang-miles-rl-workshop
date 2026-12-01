"""Preserve exact named-run artifacts before a new launch, under the CLI lock."""
from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import stat
import uuid

KINDS = {'core-cli-session', 'connector-cli-session', 'systems-cli-session'}
_RENAME = os.rename


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def namespace_paths(name):
    require(isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name),
            'Unsafe session name; use 1-64 letters, numbers, underscores, or hyphens')
    paths = {'sessions/' + name: 'directory', 'live-metrics/' + name: 'directory'}
    for suffix, logs in [('core', ('launcher',)),
                         ('connector-tools', ('launch', 'inspect', 'regrade')),
                         ('connector-transfer', ('launch', 'inspect', 'regrade')),
                         ('native-async', ('preflight', 'launch', 'analyze'))]:
        base = 'cli-' + name + '-' + suffix
        paths[base] = 'directory'
        paths.update({base + '-' + label + '.log': 'file' for label in logs})
    return paths


def _plain(path, directory=None):
    mode = path.lstat().st_mode
    require(not stat.S_ISLNK(mode), 'Symlink is not allowed in a session archive: ' + str(path))
    require(stat.S_ISREG(mode) or stat.S_ISDIR(mode), 'Nonregular archive entry: ' + str(path))
    if directory is not None:
        require(stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode),
                'Unexpected archive entry type: ' + str(path))


def _safe_tree(path, directory):
    _plain(path, directory)
    if directory:
        for parent, directories, files in os.walk(path, followlinks=False):
            for name in directories:
                _plain(Path(parent) / name, True)
            for name in files:
                _plain(Path(parent) / name, False)


def _mkdir(path):
    path.mkdir(exist_ok=True)
    _plain(path, True)


def _lock_file(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode), 'Lock path is not a regular file')
        stream = os.fdopen(fd, 'a+')
    except BaseException:
        os.close(fd)
        raise
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        stream.close()
        raise RuntimeError('A workshop job is still running; wait for it to finish before rerunning') from error
    return stream


def _receipt_ids(artifacts, name, selected):
    child_ids = set()
    for relative, kind in selected.items():
        if kind != 'directory':
            continue
        directory = artifacts / relative
        if relative == 'sessions/' + name:
            path = directory / 'session.json'
            if path.exists():
                record = json.loads(path.read_text())
                require(record['name'] == name and record['kind'] in KINDS,
                        'Existing session receipt belongs to another name or kind')
                if 'session_id' in record:
                    child_ids.add(record['session_id'])
                child = record.get('child')
                if child is not None:
                    child_ids.add(child['child_run_id'])
        path = directory / 'run.json'
        if path.exists():
            child_ids.add(json.loads(path.read_text())['child_run_id'])
    require(all(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value) for value in child_ids),
            'Existing child identity is missing or malformed; preserve evidence for inspection')
    return child_ids


def _tagged_pids(child_ids):
    if not child_ids:
        return []
    import psutil
    found = []
    for process in psutil.process_iter():
        try:
            if (process.pid != os.getpid() and process.status() != psutil.STATUS_ZOMBIE
                    and process.environ().get('WORKSHOP_CHILD_RUN_ID') in child_ids):
                found.append(process.pid)
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as error:
            raise RuntimeError('Cannot establish prior-child liveness; prior evidence was not moved') from error
    return sorted(found)


def _gpu_pids():
    from tools.process_cleanup import gpu_compute_pids
    return gpu_compute_pids()


def _save(path, record):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def _reject_incomplete(artifacts, name):
    archive_root = artifacts / 'previous-runs'
    if not archive_root.exists() and not archive_root.is_symlink():
        return
    _plain(archive_root, True)
    for bundle in archive_root.glob(name + '.prev-*'):
        _plain(bundle, True)
        manifest = bundle / 'archive.json'
        require(manifest.is_file() and not manifest.is_symlink(),
                'Unfinished prior archive requires inspection: ' + str(bundle))
        record = json.loads(manifest.read_text())
        require(record['name'] == name and record['status'] in ('archived', 'rolled_back'),
                'Unfinished prior archive requires inspection: ' + str(manifest))


@contextmanager
def _archive_interruptions():
    previous = {}
    interrupted = False
    def handler(signum, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise InterruptedError('Archive interrupted by ' + signal.Signals(signum).name)
    try:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, handler)
        yield
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)


def archive_previous(root, name):
    """Caller holds both launch locks. Never rewrite or delete prior evidence."""
    root = Path(root).resolve()
    artifacts = root / 'artifacts'
    require(artifacts.is_dir(), 'Artifact root must exist before archive')
    _plain(artifacts, True)
    _reject_incomplete(artifacts, name)
    selected = {}
    for relative, kind in namespace_paths(name).items():
        path = artifacts / relative
        current = artifacts
        for part in Path(relative).parts[:-1]:
            current /= part
            if current.exists() or current.is_symlink():
                _plain(current, True)
        if path.exists() or path.is_symlink():
            _safe_tree(path, kind == 'directory')
            selected[relative] = kind
    if not selected:
        return None
    child_ids = _receipt_ids(artifacts, name, selected)
    require(not _tagged_pids(child_ids), 'Prior run still has live child processes; no archive performed')
    require(not _gpu_pids(), 'GPU work is active; no prior session evidence was moved')
    archive_root = artifacts / 'previous-runs'
    _mkdir(archive_root)
    suffix = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8]
    bundle = archive_root / (name + '.prev-' + suffix)
    bundle.mkdir(exist_ok=False)
    record = {'schema_version': 1, 'kind': 'named-session-archive', 'name': name,
              'status': 'archiving', 'suffix': '.prev-' + suffix,
              'original_artifact_root': str(artifacts), 'archive_root': str(bundle),
              'paths': selected, 'child_run_ids': sorted(child_ids),
              'scope': 'Path relocation only; prior receipt bytes and original absolute paths are retained'}
    manifest = bundle / 'archive.json'
    _save(manifest, record)
    identities = {relative: (artifacts / relative).stat() for relative in selected}
    with _archive_interruptions():
        moved = []
        try:
            for relative in selected:
                source, destination = artifacts / relative, bundle / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                require(not destination.exists(), 'Archive destination unexpectedly exists')
                moved.append(relative)
                _RENAME(source, destination)
        except BaseException as error:
            rollback_errors = []
            for relative in reversed(moved):
                source, destination = artifacts / relative, bundle / relative
                try:
                    original = identities[relative]
                    if not destination.exists() and not destination.is_symlink():
                        current = source.lstat()
                        require((current.st_dev, current.st_ino) == (original.st_dev, original.st_ino),
                                'Unmoved original changed; no overwrite during rollback')
                        continue
                    current = destination.lstat()
                    require((current.st_dev, current.st_ino) == (original.st_dev, original.st_ino),
                            'Archived entry changed; no overwrite during rollback')
                    require(not source.exists() and not source.is_symlink(), 'Original path was recreated; no overwrite during rollback')
                    _RENAME(destination, source)
                except BaseException as rollback_error:
                    rollback_errors.append({'path': relative, 'error': type(rollback_error).__name__ + ': ' + str(rollback_error)})
            record.update(status='rollback_incomplete' if rollback_errors else 'rolled_back',
                          error=type(error).__name__ + ': ' + str(error), rollback_errors=rollback_errors)
            _save(manifest, record)
            raise RuntimeError('Session archive failed; evidence is preserved. Inspect ' + str(manifest)) from error
        record['status'] = 'archived'
        _save(manifest, record)
    print("Archived previous session '" + name + "' to " + str(bundle), flush=True)
    return bundle


@contextmanager
def launch_guard(root, name):
    """Hold the original CLI lock from archive until the final new-session write."""
    root = Path(root).resolve()
    namespace_paths(name)
    _mkdir(root / '.cache')
    _mkdir(root / 'artifacts')
    with _lock_file(root / '.cache/cli-session.lock') as cli_lock:
        with _lock_file(root / '.cache/active-run.lock'):
            require(not (root / '.cache/needs-cleanup').exists(), 'Previous cleanup remains quarantined; no archive performed')
            archive_previous(root, name)
        yield cli_lock
