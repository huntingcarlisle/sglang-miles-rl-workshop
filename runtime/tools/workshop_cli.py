#!/usr/bin/env python3
"""Run or inspect the measured core recipe from an authenticated lab terminal."""
import argparse
from contextlib import contextmanager, nullcontext
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import runtime_identity as provenance
from tools import notebook_helpers as core
from tools import live_metrics
from tools import session_archive


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate configuration key: ' + key)
        result[key] = value
    return result


def read_config(raw):
    config = json.loads(raw, object_pairs_hook=unique_pairs)
    expected = {'schema_version': 1, 'model_profile': 'core', 'num_rollout': 60,
                'rollout_batch_size': 8, 'n_samples_per_prompt': 4, 'global_batch_size': 32}
    if not isinstance(config, dict) or set(config) - {'learning_rate'} != set(expected) | {'gpus'}:
        raise ValueError('Use the complete core recipe; unknown or missing keys are rejected')
    for key, value in expected.items():
        if type(config[key]) is not type(value) or config[key] != value:
            raise ValueError('This slice preserves the measured recipe: ' + key + '=' + str(value))
    if type(config['gpus']) is not int or config['gpus'] not in (1, 2):
        raise ValueError('gpus must be 1 or 2')
    lr = config.get('learning_rate', 1e-6)
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('learning_rate must be finite and positive')
    return config


def session_path(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
        raise ValueError('Session names use 1-64 letters, numbers, underscores or hyphens')
    return ROOT / 'artifacts/sessions' / name


@contextmanager
def session_lock(name, *, shared=False):
    session_path(name)
    directory = ROOT / ".cache/notebook-locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (name + ".lock")).open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def check_learning_rate(config, argv):
    if argv.count("--lr") != 1 or float(argv[argv.index("--lr") + 1]) != config.get("learning_rate", 1e-6):
        raise ValueError("Native Miles learning rate differs from the session config")


@contextmanager
def interruption_handlers(timeout_seconds=None):
    previous = {}
    interrupted = False
    old_timer = None

    def interrupt(signum, frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            if signum == signal.SIGALRM:
                raise TimeoutError('Core CLI session deadline exceeded')
            raise KeyboardInterrupt('Terminal interrupted by ' + signal.Signals(signum).name)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous[sig] = signal.signal(sig, interrupt)
    if timeout_seconds is not None:
        previous[signal.SIGALRM] = signal.signal(signal.SIGALRM, interrupt)
        old_timer = signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        if old_timer is not None:
            signal.setitimer(signal.ITIMER_REAL, *old_timer)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run(config_path, name):
    started = time.monotonic()
    started_at = utc()
    raw = config_path.read_bytes()
    config = read_config(raw)
    if os.environ.get('WORKSHOP_DEDICATED_CONTAINER') != '1':
        raise RuntimeError('Run inside the dedicated workshop container')
    if config['gpus'] != int(os.environ.get('WORKSHOP_GPUS', '1')):
        raise ValueError('Config GPU count differs from the seat profile')
    runtime_identity = provenance.current_identity()
    image_id = provenance.docker_id(runtime_identity)
    directory = session_path(name)
    with session_archive.launch_guard(ROOT, name) as cli_lock:
        return _run_reserved(config_path, name, started, started_at, raw, config,
                             runtime_identity, image_id, directory, cli_lock)


def _run_reserved(config_path, name, started, started_at, raw, config,
                  runtime_identity, image_id, directory, cli_lock):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'config.json').write_bytes(raw)
    record = {'schema_version': 1, 'kind': 'core-cli-session', 'session_id': uuid.uuid4().hex,
              'name': name, 'started_at': started_at, 'status': 'preparing', 'timeout_seconds': 2400,
              'config_sha256': digest(directory / 'config.json'), 'config': config,
              **provenance.fields(runtime_identity), 'child': None, 'workshop_qualified': False,
              'scope': 'one core stage; full workflow, host cleanup and classroom qualification are separate'}
    receipt_path = directory / 'session.json'
    save(receipt_path, record)
    old_run_id = os.environ.get('WORKSHOP_RUN_ID')
    try:
        with interruption_handlers(max(0.001, 2400 - (time.monotonic() - started))):
            source_files = sorted((ROOT / 'tools').rglob('*.py')) + [ROOT / 'ops/versions.json']
            record['source_sha256'] = {}
            for path in source_files:
                relative = path.relative_to(ROOT)
                target = directory / 'source' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
                record['source_sha256'][str(relative)] = digest(target)
            save(receipt_path, record)
            (ROOT / '.cache').mkdir(exist_ok=True)
            with nullcontext(cli_lock):
                fcntl.flock(cli_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (ROOT / '.cache/active-run.lock').open('a+') as preflight_lock:
                    fcntl.flock(preflight_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    print('Checking this seat and its cached inputs...', flush=True)
                    core.preflight(owner_run_id=record['session_id'])
                    for source, filename in ((ROOT / 'artifacts/runtime-preflight.json', 'hardware.json'),
                                             (ROOT / '.cache/data-final/manifest.json', 'data-manifest.json')):
                        (directory / filename).write_bytes(source.read_bytes())
                    record['input_sha256'] = {key: digest(directory / key) for key in ('hardware.json', 'data-manifest.json')}
                    save(receipt_path, record)
                os.environ['WORKSHOP_RUN_ID'] = 'cli-' + name + '-core'
                record['live_metrics_context'] = live_metrics.session_context(
                    (ROOT / 'artifacts' / ('cli-' + name + '-core')).resolve(),
                    session_name=name, session_id=record['session_id'], stage_name='core')
                last_print = [None, 0.0]

                def planned(plan):
                    if record['child'] is not None:
                        raise RuntimeError('This core session permits exactly one child')
                    record['live_metrics_plan'] = live_metrics.planned_binding(record['live_metrics_context'], plan['child_run_id'])
                    native = json.loads(subprocess.check_output(plan['command'] + ['--print-command'], text=True, timeout=30))
                    check_learning_rate(config, native)
                    record['child'] = dict(plan, planned_at=utc(), native_command=native)
                    record['status'] = 'launching'
                    save(receipt_path, record)
                    print('Resolved Miles command:', json.dumps(native), flush=True)
                    print('Run evidence:', plan['output'], flush=True)

                def progress(event):
                    record['progress'] = dict(event, observed_at=utc())
                    record['status'] = 'running'
                    save(receipt_path, record)
                    state = event['progress']
                    marker = (event['stage'], state['updates'], state['version'])
                    if marker != last_print[0] or time.monotonic() - last_print[1] >= 30:
                        print(f"{event['stage']}: update {state['updates']}/60, weight version {state['version']}, "
                              f"elapsed {event['elapsed_seconds']:.0f}s, baseline={state['baseline']}, final={state['final']}", flush=True)
                        last_print[:] = [marker, time.monotonic()]

                with live_metrics.native_environment(record['live_metrics_context']):
                    result, output = core.run_training(
                        gpus=config['gpus'], prompts=config['rollout_batch_size'], samples=config['n_samples_per_prompt'],
                        global_batch=config['global_batch_size'], steps=config['num_rollout'], model_profile=config['model_profile'],
                        learning_rate=config.get('learning_rate', 1e-6),
                        plan_callback=planned, progress_callback=progress)
                child = json.loads((output / 'run.json').read_text())
                record['live_metrics'] = live_metrics.session_result(record, output, child, 'core')
                plan = record['child']
                if (output != Path(plan['output']) or child['child_run_id'] != plan['child_run_id']
                        or child['command'] != plan['native_command'] or not provenance.matches(child, runtime_identity)):
                    raise ValueError('Completed run does not match the persisted launch plan')
                if child['hardware'] != json.loads((directory / 'hardware.json').read_text()):
                    raise ValueError('Completed run used a different hardware receipt')
                if child['data_manifest'] != json.loads((directory / 'data-manifest.json').read_text()):
                    raise ValueError('Completed run used a different dataset')
                if result['steps'] != 60 or result['eval_population'] != 1319:
                    raise ValueError('Core optimizer/evaluation population differs from control')
                if not result['production_rewards_regraded'] or (config.get('learning_rate', 1e-6) == 1e-6 and not result['learning_improved']):
                    raise ValueError('Core requires production regrading and positive held-out improvement')
                if child['cleanup_errors'] or child['gpu_idle_after_cleanup'] is not True:
                    raise ValueError('Core cleanup is not verified idle')
                current_sources = sorted((ROOT / 'tools').rglob('*.py')) + [ROOT / 'ops/versions.json']
                if {str(path.relative_to(ROOT)): digest(path) for path in current_sources} != record['source_sha256']:
                    raise ValueError('Runtime source changed during the CLI session')
                record['evidence_sha256'] = {str(path.relative_to(output)): digest(path)
                                             for path in sorted(output.rglob('*')) if path.is_file()}
                record['result'] = {key: result[key] for key in ('steps', 'eval_correct_before', 'eval_correct_after',
                    'eval_population', 'learning_improved', 'weight_versions', 'sampled_peak_memory_mib_by_gpu')}
                record['cleanup'] = 'verified idle'
                record['finished_at'] = utc()
                record['elapsed_seconds'] = time.monotonic() - started
                verify_record(directory, record, name)
                if time.monotonic() - started > record['timeout_seconds']:
                    raise TimeoutError('Core CLI session deadline exceeded at final validation')
                record['status'] = 'core_evidence_validated'
    except BaseException as error:
        record['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        record['error'] = {'type': type(error).__name__, 'message': str(error)}
        record['cleanup'] = 'not established'
        if record['child'] is not None:
            recovery = Path(record['child']['output']) / 'interruption.json'
            if recovery.exists():
                record['recovery'] = json.loads(recovery.read_text())
                record['cleanup'] = record['recovery']['status']
        raise
    finally:
        if old_run_id is None:
            os.environ.pop('WORKSHOP_RUN_ID', None)
        else:
            os.environ['WORKSHOP_RUN_ID'] = old_run_id
        record['finished_at'] = utc()
        record['elapsed_seconds'] = time.monotonic() - started
        save(receipt_path, record)
    print('Core evidence validated. Session:', directory, flush=True)
    return record


def inspect(name):
    directory = session_path(name)
    record = json.loads((directory / 'session.json').read_text())
    if record['kind'] == 'connector-cli-session':
        from tools.connector_cli import inspect as inspect_connector
        return inspect_connector(name)
    if record['kind'] == 'systems-cli-session':
        from tools.recorded_systems import inspect as inspect_systems
        return inspect_systems(name)
    if record['status'] != 'core_evidence_validated':
        raise ValueError('Core session did not complete: ' + record['status'])
    return verify_record(directory, record, name)


def verify_record(directory, record, name):
    if record['schema_version'] != 1 or record['kind'] != 'core-cli-session' or record['name'] != name:
        raise ValueError('Wrong session receipt')
    if digest(directory / 'config.json') != record['config_sha256'] or read_config((directory / 'config.json').read_bytes()) != record['config']:
        raise ValueError('Config snapshot changed')
    source_root = directory / 'source'
    source_hashes = {str(path.relative_to(source_root)): digest(path)
                     for path in source_root.rglob('*') if path.is_file()}
    if source_hashes != record['source_sha256']:
        raise ValueError('Source snapshot bytes or population changed')
    if set(record['input_sha256']) != {'hardware.json', 'data-manifest.json'}:
        raise ValueError('Input snapshot population changed')
    for path, expected in record['input_sha256'].items():
        if digest(directory / path) != expected:
            raise ValueError('Input snapshot changed: ' + path)
    output = Path(record['child']['output'])
    if output.resolve() != (ROOT / 'artifacts' / ('cli-' + name + '-core')).resolve():
        raise ValueError('Unexpected child output path')
    actual = {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob('*')) if path.is_file()}
    if actual != record['evidence_sha256']:
        raise ValueError('Run evidence bytes or file population changed')
    child = json.loads((output / 'run.json').read_text())
    if live_metrics.session_result(record, output, child, 'core') != record['live_metrics']:
        raise ValueError('Native metrics result differs from the session')
    check_learning_rate(record['config'], child['command'])
    if child['child_run_id'] != record['child']['child_run_id'] or child['command'] != record['child']['native_command']:
        raise ValueError('Child identity/command mismatch')
    if provenance.record_identity(child) != provenance.record_identity(record) or child['hardware'] != json.loads((directory / 'hardware.json').read_text()):
        raise ValueError('Child image/hardware differs from session')
    if child['hardware']['gpu_count'] != record['config']['gpus'] or child['model_profile'] != 'core' or child['schedule'] != 'baseline':
        raise ValueError('Child execution profile differs from config')
    locks = json.loads((source_root / 'ops/versions.json').read_text())
    if child['miles_commit'] != locks['miles']['commit'] or child['model_asset_lock'] != locks['assets']:
        raise ValueError('Child source/model lock differs from snapshot')
    if child['data_manifest'] != json.loads((directory / 'data-manifest.json').read_text()):
        raise ValueError('Child dataset differs from snapshot')
    timeline = [record['started_at'], record['child']['planned_at'], child['started_at'],
                child['training_process_finished_at'], child['finished_at'], record['finished_at']]
    ticks = [datetime.datetime.fromisoformat(tick.replace('Z', '+00:00')) for tick in timeline]
    if any(tick.utcoffset() is None for tick in ticks) or ticks != sorted(ticks):
        raise ValueError('Child timestamps are stale or outside the session')
    if record['timeout_seconds'] != 2400:
        raise ValueError('Session deadline differs from the fixed core limit')
    elapsed = record['elapsed_seconds']
    if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or not 0 < elapsed <= record['timeout_seconds']:
        raise ValueError('Invalid or expired session duration')
    if child['cleanup_errors'] or child['gpu_idle_after_cleanup'] is not True or record['cleanup'] != 'verified idle':
        raise ValueError('Cleanup is not verified idle')
    result = core.summarize(output)
    if result['steps'] != 60 or result['eval_population'] != 1319 or not result['production_rewards_regraded'] or (record['config'].get('learning_rate', 1e-6) == 1e-6 and not result['learning_improved']):
        raise ValueError('Core evidence requirements not met')
    result_keys = {'steps', 'eval_correct_before', 'eval_correct_after', 'eval_population',
                   'learning_improved', 'weight_versions', 'sampled_peak_memory_mib_by_gpu'}
    if set(record['result']) != result_keys or {key: result[key] for key in result_keys} != record['result']:
        raise ValueError('Recomputed result differs from session record')
    return {'session': name, 'status': record['status'], 'elapsed_seconds': record['elapsed_seconds'],
            'result': record['result'], 'scope': record['scope'], 'workshop_qualified': False}


def check_requested_inputs(stage, config_path, receipt, directory):
    """Match the requested recipe, task bytes, runtime, and type before reuse."""
    from tools import connector_cli
    kinds = {'core': 'core-cli-session', 'agent': 'connector-cli-session', 'systems': 'systems-cli-session'}
    if receipt['kind'] != kinds[stage] or not provenance.matches(receipt, provenance.current_identity()):
        raise ValueError('This session belongs to a different stage or runtime. Choose a new session name.')
    raw = config_path.read_bytes()
    expected = (read_config(raw) if stage == 'core' else connector_cli.read_config(raw) if stage == 'agent' else json.loads(raw))
    if expected != receipt['config']:
        raise ValueError('The requested configuration differs from the saved run. Choose a new session name.')
    if stage == 'agent' and expected.get('task_file'):
        chosen = (config_path.parent / expected['task_file']).read_bytes()
        if (directory / 'inputs/tasks.json').read_bytes() != chosen:
            raise ValueError('The agent task packet changed. Choose a new session name.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action, help_text in [('run','train the math policy'), ('agent','train the tool-using coding policy'),
                              ('systems','inspect the recorded scheduling comparison')]:
        sub = commands.add_parser(action, help=help_text)
        sub.add_argument('--config', type=Path, required=True)
        sub.add_argument('--session', required=True)
        sub.add_argument('--if-needed', action='store_true', help='reuse a verified finished session with the same inputs')
    view = commands.add_parser('inspect', help='verify a named completed session')
    view.add_argument('--session', required=True)
    argv = list(sys.argv[1:])
    if argv[:1] == ['connector']:
        argv[0] = 'agent'
    args = parser.parse_args(argv)
    if args.action == 'inspect':
        print(json.dumps(inspect(args.session), indent=2))
        return
    if args.action == 'agent':
        from tools import connector_cli, transfer_runtime
        if not transfer_runtime.isolated():
            os.execve(transfer_runtime.PYTHON,[transfer_runtime.PYTHON,'-B',__file__,*argv],transfer_runtime.environment())
        if not args.config.exists() and args.config.name=='transfer-1gpu.json':
            args.config=args.config.with_name('agent-1gpu.json')
    from tools import recorded_systems
    stage = {'run':'core', 'agent':'agent', 'systems':'systems'}[args.action]
    directory = session_path(args.session)
    with session_lock(args.session):
        path = directory / 'session.json'
        if args.if_needed and path.is_file():
            receipt = json.loads(path.read_bytes())
            if receipt['status'] in ('core_evidence_validated','connector_evidence_validated','recorded_evidence_validated'):
                check_requested_inputs(stage,args.config,receipt,directory)
                inspect(args.session)
                print('Using completed run', args.session)
                return
        if stage == 'core':
            run(args.config,args.session)
        elif stage == 'agent':
            connector_cli.run(args.config,args.session)
        else:
            recorded_systems.run(args.config,args.session)


if __name__ == '__main__':
    main()
