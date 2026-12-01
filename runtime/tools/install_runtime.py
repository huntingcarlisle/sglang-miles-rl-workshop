"""Offline image build checks and isolated transfer installation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path('/dli/task')
BASE='/opt/sglang/bin/python3'

def call(*args): subprocess.run(list(args),check=True)

def collect_base(label):
    """Measure installed packages under the same isolated import scope as the installer."""
    command=[BASE,'-I','-B',str(ROOT/'transfer/base_probe.py')]
    result=subprocess.run(command,capture_output=True,text=True)
    logs=Path('/opt/workshop-build-checks');logs.mkdir(parents=True,exist_ok=True)
    (logs/(label+'.stdout')).write_text(result.stdout)
    (logs/(label+'.stderr')).write_text(result.stderr)
    if result.returncode:
        print(result.stdout,file=sys.stderr);print(result.stderr,file=sys.stderr)
        raise ValueError('Isolated base inventory probe failed: '+label)
    value=json.loads(result.stdout)
    if value['inventory_checks_passed'] is not True:
        raise ValueError('Isolated base inventory was not verified: '+label)
    return value

def main():
    for name in ('artifacts','.cache/kernels','.cache/runtime','reference'):(ROOT/name).mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(ROOT))
    from tools.runtime_identity import verify_packaged_content
    identity=verify_packaged_content()
    uv=Path('/usr/local/bin/uv')
    if hashlib.sha256(uv.read_bytes()).hexdigest()!='0baa11c5b1b450dca3279033a882a018fe48c2c12805515bbefa5860333359e8':
        raise ValueError('Stock v0.2 UV executable differs')
    if subprocess.check_output([str(uv),'--version'],text=True).strip()!='uv 0.13.6 (x86_64-unknown-linux-musl)':
        raise ValueError('Stock v0.2 UV version differs')
    before=collect_base('before')
    inventory=Path('/opt/workshop-build-checks/base-inventory.json')
    inventory.write_text(json.dumps(before))
    call(BASE,'-B',str(ROOT/'transfer/isolation_env.py'),'prepare','--base-python',BASE,
         '--venv','/opt/workshop-transfer-venv','--wheelhouse','/transfer-wheelhouse',
         '--requirements','/opt/workshop-env/requirements.lock','--base-inventory',str(inventory),
         '--receipt','/opt/workshop-transfer-install.json')
    call('/opt/workshop-transfer-venv/bin/python','-B','/build-support/prepare_harness_online.py')
    call('/opt/workshop-transfer-venv/bin/python','-B',str(ROOT/'transfer/prepare_harness.py'))
    call('/opt/workshop-transfer-venv/bin/python','-B','-c','import verifiers.v1.env; import renderers; import agents')
    call(BASE,str(ROOT/'tools/configure_jupyter.py'))
    call(BASE,str(ROOT/'tools/verify_viewer_runtime.py'),'--output','/opt/workshop-jupyter/viewer-runtime.json')
    call(BASE,str(ROOT/'tools/assets.py'),'verify','--root',str(ROOT/'.cache/assets'))
    call(BASE,str(ROOT/'tools/assets.py'),'verify','--root',str(ROOT/'.cache/connector-assets'),'--lock',str(ROOT/'ops/connector-assets.json'))
    for label,folder in [('core','assets'),('connector','connector-assets')]:
        if json.loads((ROOT/'ops'/('expected-'+label+'-assets.json')).read_text())!=json.loads((ROOT/'.cache'/folder/'manifest.json').read_text()):
            raise ValueError('Frozen asset-manifest bytes/selection differ: '+label)
    expected=json.loads((ROOT/'ops/prepared-data-manifest.json').read_text())
    actual=json.loads((ROOT/'.cache/data-final/manifest.json').read_text())
    if actual!=expected: raise ValueError('Prepared data selection manifest differs')
    for split in ('train','test'):
        path=ROOT/'.cache/data-final'/(split+'.jsonl')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected['splits'][split]['sha256']:
            raise ValueError('Prepared data bytes differ: '+split)
    after=collect_base('after')
    if before['packages']!=after['packages'] or before['checkouts']!=after['checkouts']:
        raise ValueError('Protected UI base changed during isolated installation')
    if verify_packaged_content()!=identity: raise ValueError('Runtime source changed during build')
    Path('/opt/workshop-build.json').write_text(json.dumps({'kind':'v020-runtime-build-checks',
       'runtime_identity':identity,'native_qualified':False,'base_package_count':len(after['packages']['all_distribution_versions']),
       'base_unchanged':True,'installation_action':'prepare','uv':{'path':str(uv),'sha256':hashlib.sha256(uv.read_bytes()).hexdigest(),'version':subprocess.check_output([str(uv),'--version'],text=True).strip()}},indent=2)+'\n')

if __name__=='__main__':main()
