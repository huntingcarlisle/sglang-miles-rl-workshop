"""Run the unchanged connector session contract under its isolated interpreter."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

PYTHON = '/opt/workshop-transfer-venv/bin/python'
ROOT = Path(__file__).resolve().parents[1]

def isolated():
    return Path(sys.prefix).resolve() == Path('/opt/workshop-transfer-venv')

def environment():
    env = dict(os.environ)
    env.update(CUDNN_HOME='/opt/sglang/lib/python3.12/site-packages/nvidia/cudnn',
               NVRTC_HOME='/opt/sglang/lib/python3.12/site-packages/nvidia/cu13',
               CURAND_HOME='/opt/sglang/lib/python3.12/site-packages/nvidia/cu13',
               UV_CACHE_DIR='/transfer-uv-cache', UV_PYTHON='/opt/sglang/bin/python3',
               UV_PYTHON_DOWNLOADS='never', UV_OFFLINE='1')
    env['LD_LIBRARY_PATH'] = ':'.join([env['CUDNN_HOME']+'/lib', env['NVRTC_HOME']+'/lib', env.get('LD_LIBRARY_PATH','')])
    env['PATH'] = '/opt/workshop-transfer-venv/bin:' + env.get('PATH', os.defpath)
    return env

def run(config_path, name):
    os.execve(PYTHON, [PYTHON, '-B', str(ROOT/'tools/workshop_cli.py'), 'connector',
                      '--config', str(config_path), '--session', name], environment())

def inspect(name):
    command = [PYTHON, '-B', str(Path(__file__).resolve()), 'inspect', name]
    result = subprocess.run(command, env=environment(), capture_output=True, text=True, check=True, timeout=300)
    return json.loads(result.stdout)

def main():
    if not isolated() or len(sys.argv) != 3 or sys.argv[1] != 'inspect':
        raise ValueError('Use the isolated connector inspection entrypoint')
    sys.path.insert(0, str(ROOT))
    from tools.connector_cli import inspect as checked_inspect
    with contextlib.redirect_stdout(sys.stderr):
        value = checked_inspect(sys.argv[2])
    print(json.dumps(value, allow_nan=False))

if __name__ == '__main__': main()
