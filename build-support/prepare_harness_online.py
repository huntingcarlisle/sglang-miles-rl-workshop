"""Build-time population of the frozen harness cache; no unpinned resolution."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from verifiers.v1.harnesses.default.harness import PROGRAM_SOURCE

raw=PROGRAM_SOURCE.encode();digest=hashlib.sha256(raw).hexdigest()
if digest!='f6d8eab3ce7deba681d71500ee15b50259a37e3c606436e0c9725fd3c9198452':raise ValueError('Frozen harness source changed')
script=Path('/tmp/vf-scripts')/(digest+'.py');script.parent.mkdir(parents=True,exist_ok=True);script.write_bytes(raw)
lock=Path(str(script)+'.lock');expected=Path('/opt/workshop-env/harness-uv.lock');shutil.copyfile(expected,lock)
env=dict(os.environ,UV_OFFLINE='0')
subprocess.run(['uv','sync','--script',str(script),'--locked','--no-config'],check=True,env=env,timeout=300)
if lock.read_bytes()!=expected.read_bytes():raise ValueError('UV changed the frozen harness lock')
