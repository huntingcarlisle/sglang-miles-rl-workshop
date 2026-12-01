"""Named terminal sessions for the frozen connector stage; no workshop qualification."""
import asyncio
from contextlib import nullcontext
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import uuid

from tools import runtime_identity as provenance
from tools import live_metrics
from tools import session_archive
from tools import connector_helpers as helper
from tools import connector_quality
from tools import connector_checks as checks
from tools import notebook_helpers as core
from tools.process_cleanup import wait_gpu_idle
from tools.workshop_cli import digest, interruption_handlers, save, session_path, unique_pairs, utc

ROOT = Path(__file__).resolve().parents[1]
KIND = 'connector-cli-session'
TIMEOUT = 1200
MODEL_FOR_TASK = {'tools': 'tools17', 'transfer': 'connector'}
CLEANUP_SCOPE = 'GPU idle observed after the connector driver reported owned cleanup; completed task controls used their existing awaited teardown, without a separate CPU-process census'
ENV_FILES = checks.REQUIRED_ENV_FILES | {'probe.py', 'env.toml', 'transfer-tasks.json', 'requirements.lock'}


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    def invalid(value):
        raise ValueError('Nonfinite JSON value: ' + value)
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_pairs, parse_constant=invalid)


def read_config(raw):
    config = json.loads(raw, object_pairs_hook=unique_pairs)
    if isinstance(config, dict) and (config.get('model_profile'), config.get('task_profile')) == ('agent', 'agent'):
        config = dict(config, model_profile='connector', task_profile='transfer')
    expected = {'schema_version': 1, 'reward_key': 'correct', 'timeout_seconds': 900}
    require(isinstance(config, dict) and set(config) == set(expected) | {'model_profile', 'gpus', 'task_profile', 'task_file'},
            'Use exactly the seven connector configuration keys')
    for key, value in expected.items():
        require(type(config[key]) is type(value) and config[key] == value, 'Frozen connector config differs: ' + key)
    require(type(config['gpus']) is int and config['gpus'] in (1, 2), 'gpus must be 1 or 2')
    require(config['task_profile'] in ('tools', 'transfer'), 'task_profile must be tools or transfer')
    require(type(config['model_profile']) is str and config['model_profile'] == MODEL_FOR_TASK[config['task_profile']],
            'Model profile differs from the frozen task/model pairing')
    if config['task_profile'] == 'tools':
        require(config['task_file'] is None, 'tools requires task_file=null')
    else:
        require(isinstance(config['task_file'], str) and bool(config['task_file'].strip()), 'transfer requires a task_file path')
    return config


def tree_hashes(root):
    return {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob('*')) if path.is_file()}


def source_files():
    files = {'project/' + str(path.relative_to(ROOT)): path for path in (ROOT / 'tools').rglob('*.py')}
    for name in ('versions.json', 'scaling-assets.json', 'connector-assets.json'):
        files['project/ops/' + name] = ROOT / 'ops' / name
    selected = set(ENV_FILES)
    selected.update(path.name for path in helper.ENV_ROOT.iterdir() if path.is_file() and path.suffix in ('.py', '.json', '.toml', '.lock'))
    selected.update(str(path.relative_to(helper.ENV_ROOT)) for path in (helper.ENV_ROOT / 'vendor').rglob('*')
                    if path.is_file() and '__pycache__' not in path.parts)
    files.update({'environment/' + name: helper.ENV_ROOT / name for name in selected})
    return dict(sorted(files.items()))


def current_sources():
    return {name: digest(path) for name, path in source_files().items()}


def wrapper_command(config, output, task_file=None, task_sha=None):
    command = [sys.executable, str(helper.ENV_ROOT / 'run_rl.py'), '--output', str(output), '--gpus', str(config['gpus']),
               '--model-profile', config['model_profile'], '--task-profile', config['task_profile']]
    if task_file is not None:
        command += ['--task-file', str(task_file.resolve()), '--task-sha256', task_sha]
    return command


def task_binding(directory, record, output=None):
    inputs = directory / 'inputs'
    expected = {'hardware.json'}
    if record['config']['task_profile'] == 'transfer':
        expected |= {'tasks.json', 'tasks.controls.json'}
    require(set(record['input_sha256']) == expected and tree_hashes(inputs) == record['input_sha256'],
            'Connector input bytes or population changed')
    if record['config']['task_profile'] == 'tools':
        require(record['task_controls'] is None, 'Tools profile must not claim transfer controls')
        return None, None
    control_execution = record['task_controls']
    require(set(control_execution) == {'status', 'started_at', 'finished_at'} and control_execution['status'] == 'completed',
            'Transfer production controls did not finish their awaited cleanup')
    path = inputs / 'tasks.json'
    packet, task_sha, _ = helper.read_task_packet(path)
    controls = read(inputs / 'tasks.controls.json')
    require(controls['all_controls_passed'] is True and controls['task_sha256'] == task_sha, 'Transfer controls/task mismatch')
    require(len(controls['tasks']) == 3 and sorted((r['idx'], r['name']) for r in controls['tasks']) ==
            sorted((r['idx'], r['name']) for r in packet), 'Transfer control task population differs')
    for row in controls['tasks']:
        require(row['scores'] == {'correct': 1.0, 'wrong': 0.0, 'malformed': 0.0, 'empty': 0.0}, 'Transfer scorer controls failed')
        require(row['reference_program_sha256'] == hashlib.sha256(helper.TRANSFER_REFERENCE_PROGRAMS[row['idx']].encode()).hexdigest(),
                'Transfer reference program changed')
    require(controls['grader_source_sha256'] == digest(helper.ENV_ROOT / 'vendor/code_golf_v1/code_golf_v1/taskset.py'),
            'Transfer controls used another production grader')
    if output is not None:
        require((output / 'source/transfer-tasks.json').read_bytes() == path.read_bytes(), 'Child task bytes differ from session input')
        require((output / 'transfer-controls.json').read_bytes() == (inputs / 'tasks.controls.json').read_bytes(),
                'Child controls differ from session controls')
    return path, task_sha


def result_fields(checked):
    inspection, quality = checked['inspection'], checked['quality']
    return {'steps': inspection['steps'], 'receiver_versions': inspection['receiver_versions'],
            'grad_norms': inspection['grad_norms'], 'gpu_memory': inspection['gpu_memory'],
            'training_attempts': quality['totals']['attempts'], 'training_correct': quality['totals']['correct'],
            'per_task': quality['per_task'], 'classroom_ready': quality['classroom_ready']}


def verify_record(directory, record, name):
    require(type(record['schema_version']) is int and record['schema_version'] == 1 and record['kind'] == KIND and record['name'] == name,
            'Wrong connector session receipt')
    require(re.fullmatch(r'[0-9a-f]{32}', record['session_id']) is not None, 'Invalid session identity')
    require(record['source_roots'] == {'project': str(ROOT), 'environment': str(helper.ENV_ROOT)}, 'Runtime source roots differ')
    require(digest(directory / 'config.json') == record['config_sha256'] and
            read_config((directory / 'config.json').read_bytes()) == record['config'], 'Config snapshot changed')
    require(bool(record['source_sha256']) and tree_hashes(directory / 'source') == record['source_sha256'] == current_sources(),
            'Runtime/source snapshot bytes or population changed')
    config, plan = record['config'], record['child']
    output = ROOT / 'artifacts' / ('cli-' + name + '-connector-' + config['task_profile'])
    require(Path(plan['output']).resolve() == output.resolve(), 'Unexpected child output directory')
    require(tree_hashes(output) == record['evidence_sha256'], 'Child evidence bytes or population changed')
    task_file, task_sha = task_binding(directory, record, output)
    require(re.fullmatch(r'[0-9a-f]{32}', plan['child_run_id']) is not None, 'Invalid child identity')
    require(plan['command'] == wrapper_command(config, output, task_file, task_sha), 'Planned wrapper command differs')
    expected_plan = {'timeout_seconds': 900, 'model_profile': config['model_profile'], 'task_profile': config['task_profile'],
                     'schedule': 'baseline', 'gpus': config['gpus'], 'steps': 3}
    require(all(type(plan[key]) is type(value) and plan[key] == value for key, value in expected_plan.items()), 'Child plan profile differs')
    provenance.record_identity(record)
    child = checks.run_contract(output, provenance.record_identity(record), config['gpus'], record)
    require(live_metrics.session_result(record, output, child, 'connector-' + config['task_profile']) == record['live_metrics'],
            'Native metrics result differs from connector session')
    terminal = child['terminal_gpu_observation']
    require(terminal['status'] == 'captured' and type(terminal['rows']) is int and terminal['rows'] == config['gpus'],
            'Terminal GPU observation is missing or incomplete')
    tail = b''.join((output / 'gpu.csv').read_bytes().splitlines(keepends=True)[-config['gpus']:])
    require(hashlib.sha256(tail).hexdigest() == terminal['csv_append_sha256'], 'Terminal GPU observation bytes differ')
    require(child['child_run_id'] == plan['child_run_id'] and child['command'] == record['native_command'], 'Child UUID/native command differs')
    # The driver deliberately reruns preflight; only its timestamp may differ.
    hardware = read(directory / 'inputs/hardware.json')
    require({k: v for k, v in child['hardware'].items() if k != 'started_at'} ==
            {k: v for k, v in hardware.items() if k != 'started_at'}, 'Child hardware differs from session preflight')
    locks = read(directory / 'source/project/ops/versions.json')
    require(child['hardware']['source_commits'] == {key: locks[key]['commit'] for key in ('miles', 'sglang', 'megatron')},
            'Released source commit differs from snapshot')
    source = output / 'source'
    require(tree_hashes(source) == child['source_sha256'], 'Child source snapshot population differs')
    require(type(record['timeout_seconds']) is int and record['timeout_seconds'] == TIMEOUT, 'Session deadline differs')
    elapsed = record['elapsed_seconds']
    require(type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 < elapsed <= TIMEOUT, 'Invalid session duration')
    require(type(record['child_call_seconds']) in (int, float) and math.isfinite(record['child_call_seconds']) and
            0 < record['child_call_seconds'] <= 900, 'Connector call exceeded its deadline')
    require(record['cleanup_scope'] == CLEANUP_SCOPE, 'Cleanup observation scope differs')
    observation = record['idle_observation']
    require(set(observation) == {'checked_at', 'gpu_pids'} and observation['gpu_pids'] == [] and record['cleanup'] == 'verified idle',
            'Post-run idle observation missing or unverified')
    timeline = [record['started_at'], hardware['started_at'], plan['planned_at'], child['hardware']['started_at'],
                child['started_at'], child['training_process_finished_at'], terminal['query_started_at'], terminal['query_finished_at'],
                child['finished_at'], observation['checked_at'], record['finished_at']]
    ticks = [checks.stamp(value) for value in timeline]
    require(ticks == sorted(ticks), 'Connector timestamps are stale or out of order')
    if config['task_profile'] == 'transfer':
        control_ticks = [checks.stamp(value) for value in (hardware['started_at'], record['task_controls']['started_at'],
                         record['task_controls']['finished_at'], plan['planned_at'])]
        require(control_ticks == sorted(control_ticks), 'Transfer control timestamps are outside the prelaunch stage')
    checked = checks.connector_check(ROOT, helper.ENV_ROOT, output, child, config['task_profile'],
                                     expected_model_profile=config['model_profile'])
    require(checked['quality']['classroom_ready'] is True and not checked['quality']['failures'], 'Connector classroom quality floor failed')
    require(checked['quality'] == read(output / 'connector-quality.json'), 'Saved quality differs from raw evidence/current evaluator')
    require(result_fields(checked) == record['result'], 'Recomputed connector result differs')
    require(record['workshop_qualified'] is False, 'One connector stage cannot qualify the workshop')
    return {'session': name, 'kind': KIND, 'status': record['status'], 'elapsed_seconds': elapsed,
            'result': record['result'], 'scope': record['scope'], 'workshop_qualified': False}


def run(config_path: Path, name: str):
    from tools import transfer_runtime
    if not transfer_runtime.isolated():
        return transfer_runtime.run(config_path, name)
    started, started_at = time.monotonic(), utc()
    config_path = Path(config_path).resolve()
    raw = config_path.read_bytes()
    config = read_config(raw)
    helper._require_runtime()
    require(str(config['gpus']) == os.environ.get('WORKSHOP_GPUS', '1'), 'Config GPU count differs from the seat')
    runtime_identity = provenance.current_identity()
    image_id = provenance.docker_id(runtime_identity)
    directory = session_path(name)
    task_raw = None
    if config['task_profile'] == 'transfer':
        _, _, task_raw = helper.read_task_packet((config_path.parent / config['task_file']).resolve())
    with session_archive.launch_guard(ROOT, name) as cli_lock:
        return _run_reserved(config_path, name, started, started_at, raw, config,
                             runtime_identity, image_id, task_raw, directory, cli_lock)


def _run_reserved(config_path, name, started, started_at, raw, config,
                  runtime_identity, image_id, task_raw, directory, cli_lock):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.json').write_bytes(raw)
    inputs = directory / 'inputs'; inputs.mkdir()
    record = {'schema_version': 1, 'kind': KIND, 'name': name, 'session_id': uuid.uuid4().hex,
              'started_at': started_at, 'status': 'preparing', 'timeout_seconds': TIMEOUT,
              'config': config, 'config_sha256': digest(directory / 'config.json'), **provenance.fields(runtime_identity),
              'source_roots': {'project': str(ROOT), 'environment': str(helper.ENV_ROOT)}, 'child': None,
              'task_controls': None, 'cleanup_scope': CLEANUP_SCOPE,
              'workshop_qualified': False, 'scope': 'One connector stage on the same three tasks; not held-out learning or full workshop qualification'}
    receipt_path = directory / 'session.json'
    save(receipt_path, record)
    prior_run_id = os.environ.get('WORKSHOP_RUN_ID')
    try:
        with interruption_handlers(max(0.001, TIMEOUT - (time.monotonic() - started))):
            record['source_sha256'] = {}
            for relative, source in source_files().items():
                target = directory / 'source' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes()); record['source_sha256'][relative] = digest(target)
            save(receipt_path, record)
            (ROOT / '.cache').mkdir(exist_ok=True)
            with nullcontext(cli_lock):
                fcntl.flock(cli_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (ROOT / '.cache/active-run.lock').open('a+') as active:
                    fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    require(not (ROOT / '.cache/needs-cleanup').exists(), 'Previous cleanup remains quarantined')
                    core.preflight(owner_run_id=record['session_id'])
                    (inputs / 'hardware.json').write_bytes((ROOT / 'artifacts/runtime-preflight.json').read_bytes())
                    task_file = None
                    if config['task_profile'] == 'transfer':
                        task_file = inputs / 'tasks.json'
                        task_file.write_bytes(task_raw)
                        helper.read_task_packet(task_file)
                        record['task_controls'] = {'status': 'running', 'started_at': utc()}
                        save(receipt_path, record)
                        asyncio.run(helper.task_controls(task_file))
                        record['task_controls'].update(status='completed', finished_at=utc())
                    record['input_sha256'] = tree_hashes(inputs)
                    task_file, task_sha = task_binding(directory, record)
                    save(receipt_path, record)
                os.environ['WORKSHOP_RUN_ID'] = 'cli-' + name
                output = ROOT / 'artifacts' / ('cli-' + name + '-connector-' + config['task_profile'])
                record['live_metrics_context'] = live_metrics.session_context(output.resolve(), session_name=name,
                    session_id=record['session_id'], stage_name='connector-' + config['task_profile'])
                last_print = [None]
                def planned(plan):
                    require(record['child'] is None, 'A connector session permits exactly one child')
                    require(plan['command'] == wrapper_command(config, output, task_file, task_sha) and
                            Path(plan['output']) == output, 'Helper launch plan differs from requested session')
                    require(re.fullmatch(r'[0-9a-f]{32}', plan['child_run_id']) is not None, 'Invalid retained child UUID')
                    record['live_metrics_plan'] = live_metrics.planned_binding(record['live_metrics_context'], plan['child_run_id'])
                    record['child'] = dict(plan, planned_at=utc()); record['status'] = 'launching'
                    save(receipt_path, record)
                    print('Connector launcher command:', json.dumps(plan['command']), flush=True)
                    print('Run evidence:', plan['output'], flush=True)
                def progress(event):
                    require(record['child'] is not None and event['child_run_id'] == record['child']['child_run_id'] and
                            Path(event['output']) == output, 'Progress identity differs from plan')
                    record['progress'] = dict(event, observed_at=utc()); record['status'] = 'running'
                    save(receipt_path, record)
                    marker = (event['stage'], event['progress']['updates'], event['progress']['version'])
                    if marker != last_print[0]:
                        print(f"{event['stage']}: updates {marker[1]}/3, receiver version {marker[2]}, elapsed {event['elapsed_seconds']:.0f}s", flush=True)
                        last_print[0] = marker
                child_started = time.monotonic()
                with live_metrics.native_environment(record['live_metrics_context']):
                    result, actual_output = helper.run_connector(gpus=config['gpus'], model_profile=config['model_profile'], task_profile=config['task_profile'],
                        task_file=task_file, reward_key='correct', timeout_seconds=900, plan_callback=planned, progress_callback=progress)
                record['child_call_seconds'] = time.monotonic() - child_started
                require(actual_output == output, 'Helper returned another output directory')
                record['native_command'] = read(output / 'run.json')['command']
                record['live_metrics'] = live_metrics.session_result(record, output, read(output / 'run.json'), 'connector-' + config['task_profile'])
                print('Native Miles command:', json.dumps(record['native_command']), flush=True)
                quality = connector_quality.evaluate(output, helper.model_profile_spec(config['model_profile'])['checkpoint'] / 'tokenizer.json',
                                                     inspector_path=helper.ENV_ROOT / 'inspect_run.py')
                save(output / 'connector-quality.json', quality)
                require(quality['classroom_ready'] is True, 'Connector classroom quality floor failed: ' + json.dumps(quality['failures']))
                # The helper's own deadline includes launch/inspection/regrade; retain it independently.
                require(0 < record['child_call_seconds'] <= 900, 'Connector call exceeded its deadline')
                checked = {'inspection': result, 'quality': quality}
                record['result'] = result_fields(checked)
                with (ROOT / '.cache/active-run.lock').open('a+') as active:
                    fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    record['idle_observation'] = {'gpu_pids': wait_gpu_idle(), 'checked_at': utc()}
                    require(record['idle_observation']['gpu_pids'] == [], 'GPU work remains after connector cleanup')
                    require(not (ROOT / '.cache/needs-cleanup').exists(), 'Connector cleanup remains quarantined')
                record['cleanup'] = 'verified idle'
                record['evidence_sha256'] = tree_hashes(output)
                record['finished_at'], record['elapsed_seconds'] = utc(), time.monotonic() - started
                record['status'] = 'verifying'
                verify_record(directory, record, name)
                require(time.monotonic() - started <= TIMEOUT, 'Connector session deadline exceeded')
                record['status'] = 'connector_evidence_validated'
    except BaseException as error:
        record['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        record['error'] = {'type': type(error).__name__, 'message': str(error)}
        record['cleanup'] = 'not established'
        if record['child'] is not None:
            recovery = Path(record['child']['output']) / 'interruption.json'
            if recovery.is_file():
                record['recovery'] = read(recovery); record['cleanup'] = record['recovery']['status']
        raise
    finally:
        if prior_run_id is None: os.environ.pop('WORKSHOP_RUN_ID', None)
        else: os.environ['WORKSHOP_RUN_ID'] = prior_run_id
        record['finished_at'], record['elapsed_seconds'] = utc(), time.monotonic() - started
        save(receipt_path, record)
    print('Connector evidence validated. Session:', directory, flush=True)
    return record


def inspect(name: str):
    from tools import transfer_runtime
    if not transfer_runtime.isolated():
        return transfer_runtime.inspect(name)
    directory = session_path(name)
    record = read(directory / 'session.json')
    require(record['status'] == 'connector_evidence_validated', 'Connector session did not complete: ' + record['status'])
    return verify_record(directory, record, name)
