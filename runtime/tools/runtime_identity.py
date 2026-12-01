"""Typed provenance for DLI content; a content digest is never a Docker ID."""
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = Path('/opt/workshop-env')
KINDS = {'docker-config-id', 'packaged-content-sha256'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def normalized(identity):
    if isinstance(identity, str):
        identity = {'kind': 'docker-config-id', 'value': identity}
    require(type(identity) is dict and set(identity) == {'kind', 'value'}, 'Malformed runtime identity')
    require(identity['kind'] in KINDS and isinstance(identity['value'], str)
            and re.fullmatch(r'sha256:[0-9a-f]{64}', identity['value']) is not None,
            'Invalid runtime identity kind or digest')
    return dict(identity)


def docker_id(identity):
    identity = normalized(identity)
    return identity['value'] if identity['kind'] == 'docker-config-id' else None


def record_identity(record):
    if 'runtime_identity' not in record:
        return normalized(record['image_id'])
    identity = normalized(record['runtime_identity'])
    require(record['image_id'] == docker_id(identity), 'Docker ID disagrees with typed runtime provenance')
    return identity


def matches(record, expected):
    return record_identity(record) == normalized(expected)


def copied_fields(record):
    """Preserve legacy records, while validating and transporting new identity."""
    record_identity(record)
    return {'runtime_identity': record['runtime_identity']} if 'runtime_identity' in record else {}


def safe(root, relative):
    require(isinstance(relative, str) and relative != '', 'Missing content path')
    relative = Path(relative)
    require(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe content path')
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()), 'Content path escapes its declared root')
    require(path.is_file() and not path.is_symlink(), 'Missing or linked packaged content')
    return path


def verify_packaged_content(root=None, env_root=None):
    root = ROOT if root is None else Path(root)
    env_root = ENV_ROOT if env_root is None else Path(env_root)
    raw = (root / 'runtime-manifest.json').read_bytes()
    manifest = json.loads(raw)
    for key, directory in (('runtime', root), ('environment', env_root)):
        for name, expected in manifest[key].items():
            require(digest(safe(directory, name)) == expected, 'Course file changed: ' + name)
    return {'kind': 'packaged-content-sha256', 'value': 'sha256:' + hashlib.sha256(raw).hexdigest()}


def current_identity(root=None, env_root=None, environ=None):
    environ = os.environ if environ is None else environ
    identity = (normalized(environ['WORKSHOP_IMAGE_ID']) if 'WORKSHOP_IMAGE_ID' in environ
                else verify_packaged_content(root, env_root))
    if 'WORKSHOP_RUNTIME_IDENTITY' in environ:
        require(normalized(json.loads(environ['WORKSHOP_RUNTIME_IDENTITY'])) == identity,
                'Transported parent identity differs from child runtime')
    return identity


def fields(identity=None):
    identity = current_identity() if identity is None else normalized(identity)
    return {'runtime_identity': identity, 'image_id': docker_id(identity)}


def assert_child_identity(expected, root=None, env_root=None):
    """A transported parent identity is a claim; compare it to the child's source."""
    actual = current_identity(root, env_root)
    require(actual == normalized(expected), 'Child runtime provenance differs from parent')
    return actual


if __name__ == '__main__':
    print(json.dumps(verify_packaged_content(), sort_keys=True))
