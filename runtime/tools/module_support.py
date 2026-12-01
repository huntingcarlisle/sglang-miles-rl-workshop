"""Exact presentation-layer contracts over the unchanged v1.3 runtime."""
import hashlib
import json
from pathlib import Path

from tools import runtime_identity as provenance
MILES = '8e419cc739fb09b5f21085aeacc7f6fd951084e1'
SOURCE = Path(__file__).resolve().parents[1] / 'lessons'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def member(root, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe relative module path')
    path = root/rel
    require(path.is_file() and not path.is_symlink(), 'Missing or linked module file: '+relative)
    return path


def verify_payload(root=SOURCE):
    root = Path(root)
    manifest_path = root.parent/'ops/module-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    require(manifest['schema_version'] == 1 and manifest['kind'] == 'modular-course-source', 'Wrong module manifest')
    require(manifest['miles_commit'] == MILES,
            'Module/runtime control differs')
    actual = {str(p.relative_to(root)) for p in root.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p != manifest_path}
    require(actual == set(manifest['files']), 'Module source file population differs')
    for name, digest in manifest['files'].items():
        require(sha(member(root, name)) == digest, 'Module source bytes changed: '+name)
    for ident, spec in manifest['modules'].items():
        book = json.loads(member(root, spec['notebook']).read_text())
        require(book['metadata']['workshop_module']['id'] == ident, 'Notebook module ID differs')
        require(len(book['cells']) == spec['cell_count'], 'Module cell population differs')
        codes = [c for c in book['cells'] if c['cell_type'] == 'code']
        require(len(codes) == spec['code_cell_count'], 'Module code population differs')
        require(len({c['id'] for c in book['cells']}) == len(book['cells']), 'Duplicate cell ID')
        require(all(c['execution_count'] is None and c['outputs'] == [] for c in codes), 'Clean module has outputs')
    return manifest, sha(manifest_path)


def validate_completion(record, spec, manifest_sha, artifact_root):
    require(record['kind'] == 'module-inspection' and record['module_id'] == spec['id'], 'Wrong module completion')
    require(record['module_manifest_sha256'] == manifest_sha, 'Completion source binding differs')
    require(record['runtime_identity'] == provenance.current_identity(),
            'Completion runtime identity differs')
    require(set(record['sessions']) == set(spec['stages']), 'Missing or extra required stage')
    require(set(record['views']) == set(spec['views']), 'Missing or extra required diagnostic view')
    require(record['scientific_human_approval'] is False, 'Inspection cannot grant scientific approval')
    require(bool(record['experiment_card']) == spec['experiment_card'], 'Experiment card contract differs')
    require((record['source_contract_commit'] == MILES) if spec['source_contract']
            else record['source_contract_commit'] is None, 'Source-only contract differs')
    require(type(record['gpu_profile']['gpu_count']) is int and record['gpu_profile']['gpu_count'] == 1,
            'Only one-GPU module execution is qualified here')
    reuse = record['explicit_core_reuse']
    require(reuse is None or (spec['id'] == '03' and record['sessions']['core']['name'] == reuse),
            'Explicit reuse does not match this module and core input')
    referenced = set()
    for stage, entry in record['sessions'].items():
        require(entry['receipt'] in record['files'] and record['files'][entry['receipt']] == entry['sha256'],
                'Session proof is missing from artifact population')
        referenced.add(entry['receipt'])
    for view in record['views'].values():
        require(bool(view['files']) and isinstance(view['evidence_mode'], str), 'Empty view proof')
        for name, digest in view['files'].items():
            require(record['files'].get(name) == digest, 'View proof is missing from artifact population')
            referenced.add(name)
    if record['experiment_card']:
        require(record['experiment_card'] in record['files'], 'Missing experiment card proof')
        referenced.add(record['experiment_card'])
    require(set(record['files']) == referenced, 'Completion file population differs')
    for relative, digest in record['files'].items():
        require(sha(member(Path(artifact_root), relative)) == digest, 'Completion artifact changed: '+relative)
    return record


def finish(ident, namespace, root=SOURCE):
    manifest, manifest_sha = verify_payload(root)
    require(ident in manifest['modules'] and namespace['MODULE_ID'] == ident, 'Wrong executing module')
    spec = manifest['modules'][ident]
    inspected, views = namespace['INSPECTED_SESSIONS'], namespace['LEARNER_VIEWS']
    require(set(inspected) == set(spec['stages']), 'Required module stages incomplete')
    require(set(views) == set(spec['views']), 'Required module views incomplete')
    artifact_root = namespace['ROOT']/'artifacts'
    inspection = namespace['INSPECTION_DIR'].resolve()
    require(inspection.is_relative_to(artifact_root.resolve()), 'Inspection escaped artifacts')
    files, sessions, derived = {}, {}, {}
    for stage, entry in inspected.items():
        path = Path(entry['path']).resolve()
        require(path.is_relative_to(artifact_root.resolve()) and sha(path) == entry['sha256'], 'Session changed')
        session = json.loads(path.read_text())
        require(session['name'] == namespace['SESSION_NAMES'][stage] and session['config']['gpus'] == 1,
                'Session name or GPU profile differs')
        require(session['kind'] == {'core':'core-cli-session','agent':'connector-cli-session',
                                    'systems':'systems-cli-session'}[stage], 'Wrong stage kind')
        require(session['runtime_identity'] == namespace['RUNTIME_IDENTITY'], 'Session runtime differs')
        relative = str(path.relative_to(artifact_root))
        files[relative] = sha(path)
        sessions[stage] = {'name': session['name'], 'receipt': relative, 'sha256': sha(path)}
    for name, view in views.items():
        directory = Path(view['output_directory']).resolve()
        require(directory.is_relative_to(inspection), 'View escaped module inspection')
        derived[name] = {'evidence_mode': view['evidence_mode'], 'files': {}}
        for filename, proof in view['files'].items():
            path = member(directory, filename)
            digest = proof['sha256'] if isinstance(proof, dict) else proof
            require(sha(path) == digest, 'View changed')
            relative = str(path.relative_to(artifact_root))
            files[relative] = digest
            derived[name]['files'][relative] = digest
    card = None
    contract = None
    if spec['experiment_card']:
        path = Path(namespace['card_path']).resolve()
        require(path.parent == inspection, 'Experiment card escaped module')
        value = json.loads(path.read_text())
        require(all(value[k] for k in ('hypothesis','one_variable','quality_check','kill_criterion')), 'Incomplete experiment card')
        card = str(path.relative_to(artifact_root))
        files[card] = sha(path)
    if spec['source_contract']:
        contract = namespace['experiment_contract']['commit']
        require(contract == MILES, 'Unverified source contract')
    profile = namespace['read_profile']()
    require(profile['receipt_sha256'] == namespace['GPU_PROFILE']['receipt_sha256'], 'Startup profile changed')
    if ident == '03':
        require(namespace['systems_checked']['mode'] == 'recorded' and namespace['native_demo']['mode'] == 'recorded',
                'One-GPU async analysis must remain recorded')
    record = {'schema_version':1,'kind':'module-inspection','module_id':ident,
              'module_manifest_sha256':manifest_sha,'runtime_identity':namespace['RUNTIME_IDENTITY'],
              'kernel_pid':namespace['MODULE_KERNEL_PID'],
              'sessions':sessions,'views':derived,'experiment_card':card,'source_contract_commit':contract,
              'files':files,'scientific_human_approval':False,
              'gpu_profile':{'gpu_count':profile['gpus'],'receipt_sha256':profile['receipt_sha256'],
                             'startup_nonce':profile['receipt']['startup_nonce']},
              'explicit_core_reuse':namespace.get('EXPLICIT_CORE_REUSE'),
              'scope':'Module inspection of declared inputs only; not a held-out learning or new-hardware claim'}
    validate_completion(record, spec, manifest_sha, artifact_root)
    path = inspection/'module-completion.json'
    path.write_text(json.dumps(record, indent=2)+'\n')
    print('Module '+ident+' inspection complete:', path)
    return record
