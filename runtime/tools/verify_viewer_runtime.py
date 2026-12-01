"""Check the installed viewer and native writer without replacing ML packages."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

FLAGS = ('--path_prefix', '--reload_interval', '--reload_multifile', '--logdir')
ADDED = {'jupyter-server-proxy': '4.6.0', 'simpervisor': '1.0.0'}


def verify():
    versions = {name: importlib.metadata.version(name) for name in
                (*ADDED, 'tensorboard', 'jupyter-server', 'aiohttp', 'tornado', 'traitlets', 'torch')}
    if any(versions[name] != version for name, version in ADDED.items()):
        raise ValueError('Viewer dependency differs from the two-package lock')
    for module in ('jupyter_server_proxy', 'simpervisor', 'aiohttp'):
        importlib.import_module(module)
    child_env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    help_result = subprocess.run([sys.executable, '-m', 'tensorboard.main', '--helpfull'],
                                 env=child_env, text=True, capture_output=True, timeout=30)
    help_text = help_result.stdout + help_result.stderr
    if help_result.returncode not in (0, 1) or any(flag not in help_text for flag in FLAGS):
        raise ValueError('Installed TensorBoard lacks the required viewer flags')
    writer = '''import json, tempfile
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
with tempfile.TemporaryDirectory(prefix='viewer-writer-probe-') as directory:
    with SummaryWriter(directory) as stream:
        stream.add_scalar('synthetic/build_writer_check', 0.5, 1)
        stream.flush()
    values = EventAccumulator(directory).Reload().Scalars('synthetic/build_writer_check')
    if len(values) != 1 or values[0].step != 1 or values[0].value != 0.5:
        raise ValueError('Native writer readback failed')
print(json.dumps({'writer': 'torch.utils.tensorboard.SummaryWriter', 'readback': True}))
'''
    result = subprocess.run([sys.executable, '-c', writer], env=child_env,
                            text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise ValueError('Installed native TensorBoard writer probe failed; inspect the build environment')
    value = json.loads(result.stdout.strip().splitlines()[-1])
    if value != {'writer': 'torch.utils.tensorboard.SummaryWriter', 'readback': True}:
        raise ValueError('Unexpected writer result')
    return {'schema_version': 1, 'kind': 'installed-viewer-capabilities', 'versions': versions,
            'required_flags': list(FLAGS), 'writer': value,
            'probe_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'scope': 'Installed imports, CLI flags, and synthetic native-writer readback; no GPU or live RL evidence'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
