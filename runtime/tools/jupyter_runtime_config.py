"""Register the workshop viewer without changing Jupyter authentication."""
import os
from pathlib import Path

from tools.live_metrics import tensorboard_server_spec


def configure(config, *, root=None, python_executable=None, port=None):
    root = Path(root or os.environ.get('WORKSHOP_ROOT', '/dli/task')).resolve(strict=True)
    artifacts = root / 'artifacts'
    if artifacts.is_symlink():
        raise ValueError('Metrics artifact root must not be a symlink')
    artifacts.mkdir(exist_ok=True)
    servers = dict(config.get('ServerProxy', {}).get('servers', {}))
    if 'tensorboard' in servers:
        raise ValueError('A tensorboard route is already configured')
    spec = tensorboard_server_spec(artifacts, python_executable=python_executable, port=port)
    # This override applies only to the viewer child, never the server or trainer.
    spec['environment'] = {'CUDA_VISIBLE_DEVICES': ''}
    servers['tensorboard'] = spec
    config.ServerProxy.servers = servers
    extensions = dict(config.get('ServerApp', {}).get('jpserver_extensions', {}))
    extensions['jupyter_server_proxy'] = True
    config.ServerApp.jpserver_extensions = extensions
    return spec
