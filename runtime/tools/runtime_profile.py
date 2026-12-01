"""Bridge assigned container GPUs into server, inspection, and exec processes.

Only CUDA probe children import Torch. read_profile never queries GPUs or imports
Torch. This verifies visible hardware, never allocation or ownership authority.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid

if __package__:
    from . import gpu_profile_selector as selector
else:
    import gpu_profile_selector as selector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECEIPT = ROOT / '.cache/runtime/gpu-profile.json'
PATH_ENV = 'WORKSHOP_GPU_PROFILE_RECEIPT'
HASH_ENV = 'WORKSHOP_GPU_PROFILE_SHA256'
SOURCE_HASHES = {'runtime_profile.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'gpu_profile_selector.py': hashlib.sha256(Path(selector.__file__).read_bytes()).hexdigest()}

CUDA_PROBE = r'''import json,sys
import torch
expected=int(sys.argv[1])
count=torch.cuda.device_count()
if count!=expected:raise RuntimeError('CUDA count differs from selected physical population')
devices=[];arithmetic=[]
for index in range(count):
 properties=torch.cuda.get_device_properties(index)
 devices.append({'index':index,'name':properties.name,'uuid':str(properties.uuid),
                 'total_memory_bytes':properties.total_memory,
                 'capability':list(torch.cuda.get_device_capability(index))})
 value=(torch.tensor([2.0],device=f'cuda:{index}')*3).item()
 if value!=6:raise RuntimeError('CUDA arithmetic control failed')
 torch.cuda.synchronize(index)
 arithmetic.append(value)
print(json.dumps({'kind':'workshop-cuda-probe','gpu_count':count,'gpu_inventory':devices,
                  'arithmetic':arithmetic,'python':sys.version,'torch_cuda':torch.version.cuda}))
'''


def require(value, message):
    if not value:
        raise selector.ProfileError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sources_checked():
    require(SOURCE_HASHES == {'runtime_profile.py':digest(__file__),
                              'gpu_profile_selector.py':digest(selector.__file__)}, 'Loaded profile source changed')


def _json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result, 'Duplicate profile JSON field: '+key);result[key]=value
        return result
    value=json.loads(raw,object_pairs_hook=pairs)
    require(type(value) is dict, 'Profile JSON must be an object')
    return value


def _environment(environ):
    return dict(os.environ if environ is None else environ)


def _masks(environ):
    return {key:environ[key] for key in selector.MASK_KEYS if key in environ}


def _reader_masks_match(recorded, current):
    # Only the measured startup void -> Docker-exec all metadata transition.
    # Effective CUDA/order masks and all other key presence/values remain exact.
    return current == recorded or (recorded.get('NVIDIA_VISIBLE_DEVICES') == 'void'
                                  and current == {**recorded, 'NVIDIA_VISIBLE_DEVICES': 'all'})


def _path(path, environ):
    selected=Path(path if path is not None else environ.get(PATH_ENV,DEFAULT_RECEIPT)).absolute()
    if path is not None and PATH_ENV in environ:
        require(selected.resolve()==Path(environ[PATH_ENV]).resolve(), 'Conflicting profile receipt path')
    return selected


def _observed_cuda(devices, expected):
    require(type(devices) is list and len(devices)==expected, 'CUDA inventory count differs')
    for row in devices:
        require(type(row) is dict and set(row)=={'index','name','uuid','total_memory_bytes','capability'}, 'Malformed CUDA inventory row')
        require(type(row['total_memory_bytes']) is int and row['total_memory_bytes']>0, 'CUDA memory observation is missing')
        require(row['capability']==[9,0] and all(type(v) is int for v in row['capability']), 'Unexpected H100 CUDA capability')
    normalized=selector.devices_checked([{key:row[key] for key in ('index','uuid','name')} for row in devices])
    require({row['index'] for row in normalized}==set(range(expected)), 'CUDA logical indices are incomplete')
    normalized.sort(key=lambda row:row['index'])
    return normalized


def _cuda_checked(observation, selection):
    require(type(observation) is dict and set(observation)=={'kind','gpu_count','gpu_inventory','arithmetic','python','torch_cuda'}, 'Malformed CUDA probe observation')
    require(observation['kind']=='workshop-cuda-probe' and type(observation['gpu_count']) is int
            and observation['gpu_count']==selection['gpus'], 'Wrong CUDA probe population')
    require(isinstance(observation['python'],str) and isinstance(observation['torch_cuda'],str), 'Missing CUDA probe runtime versions')
    values=observation['arithmetic']
    require(type(values) is list and len(values)==selection['gpus'] and all(type(v) in (int,float) and v==6 for v in values), 'CUDA arithmetic proof differs')
    devices=_observed_cuda(observation['gpu_inventory'],selection['gpus'])
    order=[row['uuid'] for row in devices]
    require(set(order)=={row['uuid'] for row in selection['inventory']['devices']}, 'CUDA UUID set differs from selected physical devices')
    requested=selection['requested_cuda_uuid_order']
    if requested is not None:require(order==requested, 'CUDA order differs from explicit UUID mask')
    return order


def _process_identity(pid=None):
    pid=os.getpid() if pid is None else pid
    require(type(pid) is int and pid>0, 'Invalid startup process ID')
    try:
        raw=Path('/proc/'+str(pid)+'/stat').read_text()
        fields=raw.rsplit(')',1)[1].split()
        require(fields[0] not in ('Z','X'), 'Startup process is no longer live')
        ticks=fields[19]
        require(re.fullmatch(r'[0-9]+',ticks), 'Malformed startup process start time')
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        require(str(uuid.UUID(boot))==boot, 'Malformed Linux boot identity')
        namespace=os.readlink('/proc/'+str(pid)+'/ns/pid')
        require(namespace==os.readlink('/proc/self/ns/pid'), 'Startup process belongs to another PID namespace')
        return {'pid':pid,'start_ticks':ticks,'boot_id':boot,'pid_namespace':namespace}
    except (OSError,IndexError,ValueError) as error:
        raise selector.ProfileError('Startup process is no longer observable: '+str(error)) from error


def _query_selection(environ):
    _sources_checked()
    require(environ.get('WORKSHOP_DEDICATED_CONTAINER')=='1', 'GPU profile selection requires the dedicated container marker')
    child=dict(environ);child.pop('JUPYTER_TOKEN',None)
    result=subprocess.run(selector.QUERY,env=child,text=True,capture_output=True,timeout=15)
    result.check_returncode()
    inventory=selector.from_nvidia_smi(result.stdout)
    selection=selector.resolve(inventory,environ.get('WORKSHOP_GPUS'),_masks(environ))
    return selection,{'query':list(selector.QUERY),'stdout':result.stdout,'stderr':result.stderr,'returncode':result.returncode}


def _query_cuda(selection, environ):
    child=dict(environ,WORKSHOP_GPUS=str(selection['gpus']))
    child.pop('JUPYTER_TOKEN',None)
    result=subprocess.run([sys.executable,'-c',CUDA_PROBE,str(selection['gpus'])],
                          env=child,text=True,capture_output=True,timeout=60)
    result.check_returncode()
    observation=_json(result.stdout)
    order=_cuda_checked(observation,selection)
    return observation,order


def _check_record(record):
    require(type(record) is dict and set(record)=={'schema_version','kind','status','startup_nonce','created_at','requested_profile',
            'selection','nvml_observation','cuda_observation','observed_cuda_uuid_order','source_sha256','scope','owner_process'}, 'Malformed ready profile receipt')
    require(type(record['schema_version']) is int and record['schema_version']==1 and record['kind']=='workshop-runtime-gpu-profile'
            and record['status']=='ready', 'GPU profile is not ready')
    require(isinstance(record['startup_nonce'],str) and re.fullmatch(r'[0-9a-f]{32}',record['startup_nonce']), 'Missing startup identity')
    require(isinstance(record['created_at'],str) and dt.datetime.fromisoformat(record['created_at']).tzinfo is not None, 'Missing startup timestamp')
    require(record['source_sha256']==SOURCE_HASHES, 'Profile was created by different source bytes')
    owner=record['owner_process']
    require(type(owner) is dict and set(owner)=={'pid','start_ticks','boot_id','pid_namespace'}, 'Malformed startup process binding')
    require(_process_identity(owner['pid'])==owner, 'Profile belongs to a previous startup process')
    raw=record['nvml_observation']
    require(type(raw) is dict and set(raw)=={'query','stdout','stderr','returncode'} and raw['query']==selector.QUERY
            and type(raw['returncode']) is int and raw['returncode']==0 and isinstance(raw['stderr'],str), 'Malformed NVML observation')
    normalized=selector.resolve(selector.from_nvidia_smi(raw['stdout']),record['requested_profile'],record['selection']['checked_masks'])
    require(normalized==record['selection'], 'Stored profile selection does not reproduce')
    require(_cuda_checked(record['cuda_observation'],normalized)==record['observed_cuda_uuid_order'], 'Stored CUDA ordering differs')
    return normalized


def _write_ready(path, record):
    path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix='.'+path.name+'-',dir=path.parent)
    try:
        with os.fdopen(descriptor,'w') as stream:
            json.dump(record,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n');stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if Path(temporary).exists():Path(temporary).unlink()


def read_profile(path=None, *, environ=None):
    """Read/check startup state only; no NVML query, Torch import, or CUDA work."""
    _sources_checked();env=_environment(environ);path=_path(path,env)
    require(path.is_file() and not path.is_symlink(), 'Ready GPU profile receipt is missing')
    raw=path.read_bytes();record=_json(raw);selection=_check_record(record);identity=hashlib.sha256(raw).hexdigest()
    if HASH_ENV in env:require(env[HASH_ENV]==identity, 'GPU profile receipt changed since this process started')
    require(_reader_masks_match(selection['checked_masks'],_masks(env)), 'Device masks/order differ from startup; no mask is rewritten')
    current=selector.resolve(selection['inventory'],env.get('WORKSHOP_GPUS'),_masks(env))
    require(current['gpus']==selection['gpus'], 'Requested profile differs from startup')
    require(digest(path)==identity, 'Profile receipt changed while reading')
    return {'gpus':selection['gpus'],'receipt_path':str(path),'receipt_sha256':identity,'receipt':record}


def _resolved_environment(profile, environ):
    result=dict(environ)
    result['WORKSHOP_GPUS']=str(profile['gpus'])
    result[PATH_ENV]=profile['receipt_path'];result[HASH_ENV]=profile['receipt_sha256']
    require(_masks(result)==_masks(environ), 'Profile bridge changed a device mask')
    return result


def initialize_profile(path=None, *, environ=None):
    """First-start bootstrap; never reads ready state or normal preflight."""
    env=_environment(environ);path=_path(path,env)
    path.unlink(missing_ok=True)
    selection,nvml=_query_selection(env)
    cuda,order=_query_cuda(selection,env)
    record={'schema_version':1,'kind':'workshop-runtime-gpu-profile','status':'ready',
            'startup_nonce':uuid.uuid4().hex,'created_at':dt.datetime.now(dt.timezone.utc).isoformat(),
            'requested_profile':env.get('WORKSHOP_GPUS'),'selection':selection,'nvml_observation':nvml,
            'cuda_observation':cuda,'observed_cuda_uuid_order':order,'source_sha256':dict(SOURCE_HASHES),
            'scope':'Assigned container visibility and short-lived child CUDA observation; no platform assignment or ownership attestation.',
            'owner_process':_process_identity()}
    _check_record(record);_sources_checked();_write_ready(path,record)
    clean_env=dict(env);clean_env.pop(HASH_ENV,None)
    return read_profile(path,environ=clean_env)


def revalidate_profile(path=None, *, environ=None):
    """Fresh NVML plus a completed CUDA child; parent retains no CUDA context."""
    env=_environment(environ);profile=read_profile(path,environ=env);record=profile['receipt']
    selection,_=_query_selection(env)
    old=record['selection']['inventory']['nvml_inventory'];new=selection['inventory']['nvml_inventory']
    require({r['index']:r['uuid'] for r in new}=={r['index']:r['uuid'] for r in old}, 'NVML device identities or indices changed')
    observation,order=_query_cuda(selection,env)
    require(order==record['observed_cuda_uuid_order'], 'CUDA UUID order changed since startup')
    require(digest(profile['receipt_path'])==profile['receipt_sha256'], 'Profile receipt changed during revalidation')
    final=read_profile(profile['receipt_path'],environ=env)
    require(final['receipt_sha256']==profile['receipt_sha256'], 'Profile receipt changed before exec')
    return final


def compare_preflight(hardware, profile=None, *, path=None, environ=None):
    """Called after existing arithmetic, source-pin, and grader checks succeed."""
    current=read_profile(path,environ=environ)
    if profile is not None:
        require(current['receipt_sha256']==profile['receipt_sha256'] and current['receipt_path']==profile['receipt_path'], 'Profile changed during preflight')
    record=current['receipt'];expected=current['gpus']
    require(type(hardware['gpu_count']) is int and hardware['gpu_count']==expected, 'Per-run CUDA count differs')
    devices=_observed_cuda(hardware['gpu_inventory'],expected)
    order=[row['uuid'] for row in devices]
    require(order==record['observed_cuda_uuid_order'], 'Per-run CUDA UUID set/order differs from startup')
    driver={}
    for line in hardware['driver_inventory']:
        columns=[value.strip() for value in next(csv.reader([line],skipinitialspace=True))]
        require(len(columns)==3 and re.fullmatch(r'0|[1-9][0-9]*',columns[0]), 'Malformed per-run driver inventory')
        index=int(columns[0]);require(index not in driver, 'Duplicate driver index')
        require(re.fullmatch(r'[0-9]+(?:\.[0-9]+)+',columns[2]), 'Malformed driver version')
        driver[index]=selector.gpu_uuid(columns[1])
    require(driver=={row['index']:row['uuid'] for row in record['selection']['inventory']['nvml_inventory']}, 'Per-run NVML UUID population differs from startup')
    return {'receipt_sha256':current['receipt_sha256'],'startup_nonce':record['startup_nonce'],'gpu_count':expected,
            'observed_cuda_uuid_order':order,'scope':'Per-run CUDA and NVML identity/order comparison; arithmetic/source/grader checks remain with preflight.'}


def exec_with_profile(command, *, initialize=False, path=None, environ=None):
    require(type(command) is list and bool(command) and all(isinstance(v,str) and v for v in command), 'A nonempty command is required')
    env=_environment(environ)
    profile=initialize_profile(path,environ=env) if initialize else revalidate_profile(path,environ=env)
    resolved=_resolved_environment(profile,env)
    os.execvpe(command[0],command,resolved)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt',type=Path)
    commands=parser.add_subparsers(dest='action',required=True)
    for action in ('start','exec'):
        sub=commands.add_parser(action);sub.add_argument('command',nargs=argparse.REMAINDER)
    sub=commands.add_parser('read');sub.add_argument('--format',choices=('json','count'),default='json')
    args=parser.parse_args(argv)
    try:
        if args.action=='read':
            value=read_profile(args.receipt)
            print(value['gpus'] if args.format=='count' else json.dumps(value,sort_keys=True,indent=2))
        else:
            command=args.command[1:] if args.command[:1]==['--'] else args.command
            exec_with_profile(command,initialize=args.action=='start',path=args.receipt)
        return 0
    except (selector.ProfileError,OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as error:
        print('GPU profile bridge rejected: '+str(error),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
