"""Local TensorBoard delivery configuration and immutable run-directory bindings.

No process is started here. The main launcher owns native Miles arguments and
the lifecycle of training. Jupyter Server Proxy owns the viewer process.
"""
import hashlib
from contextlib import contextmanager
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import sys
import subprocess
import time
import tempfile
from urllib.parse import unquote, urlsplit

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_CHILD = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class LiveMetricsError(ValueError):
    pass


def _require(condition, message):
    if not condition:
        raise LiveMetricsError(message)


def _name(value, label):
    _require(isinstance(value, str) and _NAME.fullmatch(value), "Invalid " + label)
    return value


def _root(value):
    path = Path(value)
    _require(path.is_absolute() and path.is_dir() and not path.is_symlink(), "Use an existing absolute non-symlink root")
    return path.resolve()


def _safe_path(root, parts):
    current = root
    for part in parts:
        current = current / part
        _require(not current.is_symlink(), "Symlink in live-metrics path")
        _require(current.resolve().is_relative_to(root), "Live-metrics path escaped its root")
    return current


def _binding(artifact_root, session_name, stage_name, child_run_id, session_id=None):
    root = _root(artifact_root)
    _name(session_name, "session name")
    _name(stage_name, "stage name")
    _require(isinstance(child_run_id, str) and _CHILD.fullmatch(child_run_id), "Invalid child run ID")
    path = _safe_path(root, ("live-metrics", session_name, stage_name, child_run_id))
    record = {
        "schema_version": 1,
        "kind": "tensorboard-run-binding",
        "artifact_root": str(root),
        "session_name": session_name,
        "stage_name": stage_name,
        "child_run_id": child_run_id,
        "log_directory": str(path),
    }
    if session_id is not None:
        _require(type(session_id) is str and _CHILD.fullmatch(session_id), "Invalid session ID")
        record.update(schema_version=2, session_id=session_id)
    return record


def _result(record, raw):
    return {
        "binding": record,
        "binding_path": str(Path(record["log_directory"]) / "binding.json"),
        "binding_sha256": hashlib.sha256(raw).hexdigest(),
        "log_directory": record["log_directory"],
        "native_logging": {"args": ["--use-tensorboard"], "environment": {"TENSORBOARD_DIR": record["log_directory"]}},
        "scope": "Destination binding only; not proof a native writer ran or metrics are valid",
    }


def create_run_binding(artifact_root, *, session_name, stage_name, child_run_id, session_id=None):
    """Create one fresh named destination; never reuse an existing run directory."""
    record = _binding(artifact_root, session_name, stage_name, child_run_id, session_id)
    path = Path(record["log_directory"])
    _require(not path.exists(), "Live-metrics child directory already exists; select a new child/session")
    path.parent.mkdir(parents=True, exist_ok=True)
    _binding(artifact_root, session_name, stage_name, child_run_id, session_id)
    path.mkdir(exist_ok=False)
    raw = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    with (path / "binding.json").open("xb") as stream:
        stream.write(raw)
    return _result(record, raw)


def validate_run_binding(binding_path, *, artifact_root, session_name, stage_name,
                         child_run_id, expected_sha256, session_id=None):
    """Validate the recorded destination against caller-supplied session identity."""
    expected = _binding(artifact_root, session_name, stage_name, child_run_id, session_id)
    path = Path(binding_path)
    expected_path = Path(expected["log_directory"]) / "binding.json"
    _require(path.is_absolute() and path == expected_path and path.is_file() and not path.is_symlink(),
             "Binding file/path differs from the expected child")
    _require(isinstance(expected_sha256, str) and _DIGEST.fullmatch(expected_sha256), "Invalid expected binding hash")
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Binding hash changed")
    def pairs(items):
        record = {}
        for key, value in items:
            _require(key not in record, "Duplicate binding field")
            record[key] = value
        return record
    record = json.loads(raw, object_pairs_hook=pairs)
    _require(type(record) is dict and set(record) == set(expected) and
             type(record["schema_version"]) is int and record == expected,
             "Binding fields differ from the expected session/stage/child")
    return _result(record, raw)


def tensorboard_prefix(base_url, route_name="tensorboard"):
    """Return an absolute path prefix, preserving Jupyter's actual base URL."""
    _name(route_name, "route name")
    _require(isinstance(base_url, str), "Invalid Jupyter base URL")
    parsed = urlsplit(base_url)
    _require(not parsed.scheme and not parsed.netloc and not parsed.query and not parsed.fragment,
             "Jupyter base URL must be a path, not an origin/query")
    decoded = unquote(parsed.path)
    _require(decoded.startswith("/") and "//" not in decoded and
             not any(part in (".", "..") for part in decoded.split("/")), "Unsafe Jupyter base path")
    _require("\\" not in decoded and not any(ord(c) < 32 for c in decoded), "Invalid Jupyter base path")
    return parsed.path.rstrip("/") + "/" + route_name


def tensorboard_server_spec(log_root, *, python_executable=None, route_name="tensorboard", port=None):
    """Build a Jupyter Server Proxy named-server spec; does not start a server.

    Install the proxy in the Jupyter server environment. Production may use its
    existing compatible TensorBoard; this helper does not install/upgrade it.
    """
    root = _root(log_root)
    _name(route_name, "route name")
    executable = Path(python_executable or sys.executable)
    _require(executable.is_absolute() and executable.is_file() and os.access(executable, os.X_OK),
             "Use an explicit executable Python interpreter")
    if port is not None:
        _require(type(port) is int and 1024 <= port <= 65535, "Invalid viewer port")

    def command(port, base_url):
        _require(type(port) is int and 1024 <= port <= 65535, "Invalid assigned viewer port")
        return [str(executable), "-m", "tensorboard.main", "--host", "127.0.0.1",
                "--port", str(port), "--logdir", str(root),
                "--path_prefix", tensorboard_prefix(base_url, route_name),
                "--reload_interval", "1", "--reload_multifile=true"]

    spec = {
        "command": command,
        "absolute_url": True,
        "timeout": 45,
        "launcher_entry": {"title": "Live RL metrics", "enabled": True},
        "new_browser_tab": True,
    }
    if port is not None:
        spec["port"] = port
    return spec


CONTEXT_ENV = "WORKSHOP_METRICS_CONTEXT"
OBSERVATIONS = "live-observations.jsonl"


def session_context(output, *, session_name, session_id, stage_name):
    """Pure prelaunch context; does not allocate the future raw run directory."""
    path=Path(output)
    _require(path.is_absolute() and path == path.resolve(), "Explicit resolved metrics output required")
    for parent in (path,*path.parents):
        _require(not parent.is_symlink(), "Symlink in metrics output")
    _name(session_name,"session name");_name(stage_name,"stage name")
    _require(type(session_id) is str and _CHILD.fullmatch(session_id), "Invalid session ID")
    return {"schema_version":1,"kind":"native-tensorboard-context","output":str(path),
            "session_name":session_name,"session_id":session_id,"stage_name":stage_name}


def _context(output, environment):
    raw=environment.get(CONTEXT_ENV)
    if raw is None:return None
    def pairs(items):
        result={}
        for key,value in items:
            _require(key not in result,"Duplicate metrics context field");result[key]=value
        return result
    record=json.loads(raw,object_pairs_hook=pairs)
    expected=session_context(Path(output).resolve(),session_name=record["session_name"],session_id=record["session_id"],stage_name=record["stage_name"])
    _require(type(record["schema_version"]) is int and record == expected,"Metrics context differs from this session/output")
    return record


@contextmanager
def native_environment(context):
    """Enter before helpers copy os.environ; always restore the caller's values."""
    keys=(CONTEXT_ENV,"TENSORBOARD_DIR")
    prior={key:os.environ.get(key) for key in keys}
    _require(prior[CONTEXT_ENV] is None,"Do not nest a native metrics session")
    try:
        os.environ[CONTEXT_ENV]=json.dumps(context,sort_keys=True)
        _context(context["output"],os.environ)
        os.environ.pop("TENSORBOARD_DIR",None)
        yield
    finally:
        for key,value in prior.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value


def native_arguments(output, environment=None):
    return ["--use-tensorboard"] if _context(output,os.environ if environment is None else environment) else []


def planned_binding(context, child_run_id):
    """Persist deterministic binding bytes/hash before the child creates its tree."""
    _require(type(child_run_id) is str and _CHILD.fullmatch(child_run_id), "Invalid planned child ID")
    checked=session_context(context["output"],session_name=context["session_name"],session_id=context["session_id"],stage_name=context["stage_name"])
    _require(context == checked,"Invalid metrics context")
    record={"schema_version":2,"kind":"tensorboard-run-binding","artifact_root":context["output"],
            "session_name":context["session_name"],"session_id":context["session_id"],"stage_name":context["stage_name"],
            "child_run_id":child_run_id,"log_directory":str(Path(context["output"])/"live-metrics"/context["session_name"]/context["stage_name"]/child_run_id)}
    raw=(json.dumps(record,sort_keys=True,indent=2)+"\n").encode()
    return _result(record,raw)


def prepare_native(output, child_run_id, environment):
    """Called inside the launcher before Ray or Miles starts; no GPU operations."""
    context=_context(output,environment)
    if context is None:return None
    _require(environment.get("WORKSHOP_CHILD_RUN_ID") == child_run_id,"Metrics child environment differs")
    _require("TENSORBOARD_DIR" not in environment,"Refuse an inherited unbound TensorBoard destination")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from importlib.metadata import version
    _require(callable(EventAccumulator.Reload) and callable(EventAccumulator.Scalars),"Existing TensorBoard lacks scalar reader API")
    binding=create_run_binding(Path(output).resolve(),session_name=context["session_name"],session_id=context["session_id"],
                               stage_name=context["stage_name"],child_run_id=child_run_id)
    _require(binding == planned_binding(context,child_run_id),"Created binding differs from planned bytes")
    environment.update(binding["native_logging"]["environment"])
    environment["WORKSHOP_METRICS_BINDING_SHA256"]=binding["binding_sha256"]
    environment["WORKSHOP_METRICS_BINDING_PATH"]=binding["binding_path"]
    Path(binding["log_directory"],OBSERVATIONS).touch(exist_ok=False)
    return {**binding,"tensorboard_version":version("tensorboard"),"context":context,
            "evidence_scope":"Native event capture configured; advancement and browser delivery require observation"}


def _event_files(log_directory):
    root=Path(log_directory)
    result={}
    for path in sorted(root.rglob("*")):
        _require(not path.is_symlink(),"Symlink in native metric evidence")
        if path.is_file() and path.name.startswith("events.out.tfevents."):
            raw=path.read_bytes()
            result[str(path.relative_to(root))]={"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    return result


def _decode_prefixes(payloads):
    """Decode captured bytes offline; temporary copies are never viewer inputs."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    scalars={}
    with tempfile.TemporaryDirectory(prefix="workshop-offline-metrics-prefix-") as temporary:
        for name,raw in payloads.items():
            relative=Path(name)
            _require(not relative.is_absolute() and '..' not in relative.parts and relative.name.startswith('events.out.tfevents.'),
                     'Unsafe event prefix name')
            path=Path(temporary)/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
            accumulator=EventAccumulator(str(path),size_guidance={"scalars":0},purge_orphaned_data=False)
            accumulator.Reload()
            for tag in accumulator.Tags()["scalars"]:
                if not tag.startswith(("train/","rollout/")):continue
                rows=accumulator.Scalars(tag)
                _require(all(type(row.step) is int and row.step >= 0 and math.isfinite(row.value) and math.isfinite(row.wall_time) for row in rows),
                         "Malformed native scalar observation")
                if rows:
                    prior=scalars.get(tag,{'count':0,'max_step':0})
                    scalars[tag]={"count":prior['count']+len(rows),"max_step":max(prior['max_step'],max(row.step for row in rows))}
    return scalars


def scalar_snapshot(binding):
    """Capture real event bytes first, then derive counts from exactly that prefix."""
    root=Path(binding["log_directory"])
    payloads={}
    for path in sorted(root.rglob('*')):
        _require(not path.is_symlink(),'Symlink in native metric evidence')
        if path.is_file() and path.name.startswith('events.out.tfevents.'):
            payloads[str(path.relative_to(root))]=path.read_bytes()
    return {"scalars":_decode_prefixes(payloads),
            "event_files":{name:{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in payloads.items()}}


def wait_for_native(process, binding, timeout_seconds):
    """Keep the original deadline; capture scalar advances only while child lives."""
    if binding is None:return process.wait(timeout=timeout_seconds)
    deadline=time.monotonic()+timeout_seconds
    previous=None
    while True:
        code=process.poll()
        if code is not None:return code
        snapshot=scalar_snapshot(binding)
        observed_at=dt.datetime.now(dt.timezone.utc).isoformat()
        alive_after=process.poll() is None
        if alive_after and snapshot["scalars"] and snapshot["scalars"] != previous:
            row={"schema_version":1,"binding_sha256":binding["binding_sha256"],
                 "session_id":binding["binding"]["session_id"],"child_run_id":binding["binding"]["child_run_id"],
                 "observed_at":observed_at,"child_alive_before":True,"child_alive_after":True,**snapshot}
            with Path(binding["log_directory"],OBSERVATIONS).open("a") as stream:
                stream.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n");stream.flush();os.fsync(stream.fileno())
            previous=snapshot["scalars"]
        remaining=deadline-time.monotonic()
        if remaining <= 0:raise subprocess.TimeoutExpired(process.args if hasattr(process,"args") else "native child",timeout_seconds)
        try:return process.wait(timeout=min(2.0,remaining))
        except subprocess.TimeoutExpired:pass


def finalize_native(binding):
    """Seal captured bytes after native writer/process cleanup, before run receipt."""
    if binding is None:return None
    path=Path(binding["log_directory"],OBSERVATIONS)
    raw=path.read_bytes()
    return {**binding,"observation_file":str(path),"observation_sha256":hashlib.sha256(raw).hexdigest(),
            "event_files":_event_files(binding["log_directory"])}


def inspect_native(output, receipt, *, context, child_run_id, require_advanced=False):
    """Check binding and recorded liveness witnesses; not browser-viewer proof.

    A configured but unobserved logger remains an explicit negative. Qualification
    can require both native train and rollout counters to advance before exit.
    """
    expected=session_context(Path(output).resolve(),session_name=context["session_name"],session_id=context["session_id"],stage_name=context["stage_name"])
    _require(context == expected and receipt["child_run_id"] == child_run_id,"Foreign metrics session or child")
    _require("live_metrics" in receipt,"Native receipt is missing metrics binding")
    stored=receipt["live_metrics"]
    _require(type(stored) is dict and stored["context"] == context,"Missing/foreign metrics context in native receipt")
    verified=validate_run_binding(stored["binding_path"],artifact_root=Path(output).resolve(),session_name=context["session_name"],
                                 session_id=context["session_id"],stage_name=context["stage_name"],child_run_id=child_run_id,
                                 expected_sha256=stored["binding_sha256"])
    for key,value in verified.items():_require(stored[key] == value,"Native metrics binding metadata differs: "+key)
    _require(receipt["command"].count("--use-tensorboard") == 1,"Native command lacks the single released TensorBoard flag")
    path=Path(stored["log_directory"],OBSERVATIONS)
    _require(stored["observation_file"] == str(path) and not path.is_symlink(),"Unexpected live observation path")
    raw=path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == stored["observation_sha256"],"Live observation bytes changed")
    _require(_event_files(stored["log_directory"]) == stored["event_files"],"Native event bytes or population changed")
    previous=None;advanced=set();count=0;last=None
    start=dt.datetime.fromisoformat(receipt["started_at"])
    end=dt.datetime.fromisoformat(receipt["training_process_finished_at"])
    _require(start.utcoffset() is not None and end.utcoffset() is not None and start < end,"Invalid native metrics process window")
    for line in raw.decode().splitlines():
        row=json.loads(line)
        _require(type(row) is dict and set(row) == {"schema_version","binding_sha256","session_id","child_run_id","observed_at",
                 "child_alive_before","child_alive_after","scalars","event_files"},"Malformed live observation schema")
        _require(type(row["schema_version"]) is int and row["schema_version"] == 1 and row["binding_sha256"] == stored["binding_sha256"] and
                 row["session_id"] == context["session_id"] and row["child_run_id"] == child_run_id and
                 row["child_alive_before"] is True and row["child_alive_after"] is True,"Foreign/unconfirmed live observation")
        tick=dt.datetime.fromisoformat(row["observed_at"])
        _require(tick.utcoffset() is not None and start <= tick < end and (last is None or tick > last),"Live observation outside ordered process window")
        _require(type(row['scalars']) is dict and bool(row['scalars']) and type(row['event_files']) is dict and bool(row['event_files']),
                 'Live observation needs real scalars and event files')
        prefixes={}
        for name,entry in row["event_files"].items():
            _require(name in stored["event_files"] and type(entry) is dict and set(entry) == {'bytes','sha256'}
                     and type(entry["bytes"]) is int and entry["bytes"] >= 0,"Unknown native event prefix")
            data=Path(stored["log_directory"],name).read_bytes()
            _require(len(data) >= entry["bytes"] and hashlib.sha256(data[:entry["bytes"]]).hexdigest() == entry["sha256"],"Observed native event prefix was rewritten")
            prefixes[name]=data[:entry['bytes']]
        _require(_decode_prefixes(prefixes) == row['scalars'],'Recorded scalar counts/steps differ from the witnessed event bytes')
        for tag,value in row["scalars"].items():
            _require(tag.startswith(("train/","rollout/")) and type(value) is dict and set(value) == {'count','max_step'}
                     and type(value["count"]) is int and value["count"] > 0
                     and type(value["max_step"]) is int and value["max_step"] >= 0,"Malformed recorded scalar summary")
            if previous is not None and tag in previous:
                _require(value['count'] >= previous[tag]['count'] and value['max_step'] >= previous[tag]['max_step'],
                         'Native scalar observation moved backwards')
            if previous is not None and tag in previous and value["count"] > previous[tag]["count"] and value["max_step"] > previous[tag]["max_step"]:
                advanced.add(tag.split("/")[0])
        previous=row["scalars"];last=tick;count+=1
    worker_components=set()
    for event_path in sorted(Path(output,'events').glob('*.jsonl')):
        _require(not event_path.is_symlink(),'Linked native environment events')
        for line in event_path.read_text().splitlines():
            event=json.loads(line)
            if event['type'] != 'env_report':continue
            variables=event['report']['process']['env_vars']
            if variables.get('WORKSHOP_CHILD_RUN_ID') != child_run_id:continue
            if 'TENSORBOARD_DIR' in variables:
                _require(variables['TENSORBOARD_DIR'] == stored['log_directory'] and
                         variables.get('WORKSHOP_METRICS_BINDING_SHA256') == stored['binding_sha256'],
                         'Native worker inherited another metrics destination/binding')
                worker_components.add(event['source']['component'])
    status="native_train_and_rollout_advanced_while_alive" if advanced == {"train","rollout"} else "native_advancement_not_established"
    _require(not require_advanced or advanced == {"train","rollout"},"Native train/rollout advancement before completion was not established")
    _require(not require_advanced or {'actor','rollout_executor'} <= worker_components,
             'Native actor/rollout worker metrics environment propagation was not established')
    return {"status":status,"live_observations":count,"advanced_groups":sorted(advanced),
            "binding_path":stored["binding_path"],"binding_sha256":stored["binding_sha256"],
            "log_directory":stored["log_directory"],"observation_sha256":stored["observation_sha256"],
            "event_files":stored["event_files"],"browser_delivery_verified":False,
            "worker_components_with_bound_environment":sorted(worker_components),
            "scope":"Launcher observed real event scalars with native child alive; browser delivery is a separate check"}


def session_result(record, output, child, stage_name, *, require_advanced=False):
    context=session_context(Path(output).resolve(),session_name=record["name"],session_id=record["session_id"],stage_name=stage_name)
    _require(record["live_metrics_context"] == context,"Session metric context changed")
    _require(record["live_metrics_plan"] == planned_binding(context,record["child"]["child_run_id"]),"Session metric binding plan changed")
    return inspect_native(output,child,context=context,child_run_id=record["child"]["child_run_id"],require_advanced=require_advanced)
