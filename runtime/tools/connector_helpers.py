"""Notebook orchestration and task data; production Miles/Verifiers own execution."""
import asyncio
import csv
import datetime
import math
import hashlib
import html
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid



ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = Path("/opt/workshop-env")
TRANSFER_REFERENCE_PROGRAMS = {
    0: 'print(" ".join(str(n * (n + 1) // 2) for n in range(1, 6)))',
    1: 'print(",".join(str(len(word)) for word in "red green blue".split()))',
    2: 'import json\nvalues = [2, 4, 6]\nprint(json.dumps({"count": len(values), "sum": sum(values)}, separators=(",", ":")))',
}


def model_profile_spec(profile):
    profiles = {"core": ("Qwen3-0.6B", ".cache/assets/model", "ops/versions.json", False),
                "larger": ("Qwen3-1.7B", ".cache/scaling-assets/model", "ops/scaling-assets.json", False),
                "connector": ("Qwen3-4B", ".cache/connector-assets/model", "ops/connector-assets.json", True),
                "tools17": ("Qwen3-1.7B", ".cache/scaling-assets/model", "ops/scaling-assets.json", True)}
    if profile not in profiles:
        raise ValueError("Unknown connector model profile: " + str(profile))
    model, checkpoint, lock, offload = profiles[profile]
    return {"model_id": model, "checkpoint": ROOT / checkpoint, "lock": ROOT / lock,
            "alias": ROOT / ".cache" / ("models--Qwen--" + model), "cpu_offload": offload}


def connector_asset_lock(profile="connector"):
    expected = {"connector": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
                "tools17": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")}
    if profile not in expected:
        raise ValueError("Asset-lock receipt requires an offloaded connector profile")
    lock = json.loads(model_profile_spec(profile)["lock"].read_text())
    models = [entry for entry in lock["assets"] if entry["name"] == "model"]
    if len(models) != 1 or (models[0]["repo_id"], models[0]["revision"]) != expected[profile]:
        raise ValueError("Connector asset lock does not identify the measured model revision: " + profile)
    return lock


def append_terminal_observation(path, expected_gpus, env):
    """Append one real NVML query after the periodic sampler has stopped."""
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as stream:
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                raise ValueError("Periodic GPU CSV ends in a partial row; refusing to repair it")
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    query = ["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
    result = subprocess.run(query, env=dict(env, TZ="UTC"), text=True, capture_output=True, check=True, timeout=10)
    raw = result.stdout
    rows = list(csv.reader(raw.splitlines()))
    if len(rows) != expected_gpus:
        raise ValueError("Terminal GPU query has the wrong device population")
    observed = {}
    for row in rows:
        if len(row) != 4:
            raise ValueError("Malformed terminal GPU query row")
        stamp = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc)
        device, memory, utilization = int(row[1]), float(row[2]), float(row[3])
        if device < 0 or device in observed or not math.isfinite(memory) or memory < 0 or not math.isfinite(utilization) or not 0 <= utilization <= 100:
            raise ValueError("Invalid terminal GPU query values")
        observed[device] = stamp.isoformat()
    if not raw.endswith("\n"):
        raw += "\n"
    with path.open("ab") as stream:
        stream.write(raw.encode())
    return {"status": "captured", "query": query, "rows": len(rows), "timestamps_utc": observed,
            "csv_append_sha256": hashlib.sha256(raw.encode()).hexdigest(), "query_started_at": started,
            "query_finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "scope": "Actual one-shot observation after periodic sampler stop and before Ray cleanup; no interpolation"}


def progress(output):
    from tools.notebook_helpers import progress as read_progress
    return read_progress(output)


def recover_launcher(*args, **kwargs):
    from tools.process_cleanup import recover_launcher as recover
    return recover(*args, **kwargs)


def validate_task_packet(packet):
    """Validate data only. Never execute a learner's prompt or expected output."""
    if not isinstance(packet, list) or len(packet) != 3:
        raise ValueError("Supply exactly three coding tasks")
    names, prompts, ids = set(), set(), set()
    for row in packet:
        if not isinstance(row, dict) or set(row) != {"idx", "name", "prompt", "expected"}:
            raise ValueError("Each task needs exactly idx, name, prompt and expected")
        if type(row["idx"]) is not int or row["idx"] not in (0, 1, 2):
            raise ValueError("Task IDs must be the integers 0, 1 and 2")
        if not isinstance(row["name"], str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", row["name"]):
            raise ValueError("Use a short lowercase task name with optional hyphens")
        for key, limit in (("prompt", 2000), ("expected", 512)):
            value = row[key]
            if not isinstance(value, str) or not value or value != value.strip() or len(value) > limit:
                raise ValueError(f"Task {key} must be nonempty, trimmed text of at most {limit} characters")
        if row["idx"] in ids or row["name"] in names or row["prompt"] in prompts:
            raise ValueError("Task IDs, names and prompts must be distinct")
        if row["name"] in {"simple-sum", "fibonacci", "reverse-str"}:
            raise ValueError("Choose distinct task names outside the demonstration set")
        ids.add(row["idx"]); names.add(row["name"]); prompts.add(row["prompt"])
    return json.loads(json.dumps(packet))


def read_task_packet(path, expected_sha256=None):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Task packet changed after hashing; rerun its reward controls")
    return validate_task_packet(json.loads(raw)), digest, raw


def write_task_packet(packet):
    packet = validate_task_packet(packet)
    directory = ROOT / "artifacts/learner-tasks"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("transfer-" + uuid.uuid4().hex + ".json")
    with path.open("x") as stream:
        stream.write(json.dumps(packet, indent=2) + "\n")
    return path


def snapshot_transfer_config(template, task_file, source, expected_sha256=None):
    """Workers read an immutable per-run copy with its checksum in their config."""
    _, digest, raw = read_task_packet(task_file, expected_sha256)
    source = Path(source).resolve()
    source.mkdir(parents=True, exist_ok=True)
    packet = source / "transfer-tasks.json"
    packet.write_bytes(raw)
    text = Path(template).read_text()
    replacements = {'tasks_path = "transfer-tasks.json"': 'tasks_path = ' + json.dumps(str(packet)),
                    'tasks_sha256 = ""': 'tasks_sha256 = ' + json.dumps(digest)}
    for before, after in replacements.items():
        if text.count(before) != 1:
            raise ValueError("Transfer template task fields changed")
        text = text.replace(before, after)
    (source / "transfer-env-template.toml").write_bytes(Path(template).read_bytes())
    config = source / "transfer-env.toml"
    config.write_text(text)
    return config


def _require_runtime():
    if sys.platform != "linux" or os.environ.get("WORKSHOP_DEDICATED_CONTAINER") != "1":
        raise RuntimeError("Run connector jobs and grading only inside the dedicated workshop image")
    if os.environ.get("UV_OFFLINE") != "1":
        raise RuntimeError("The connector requires its pre-cached offline harness")


def _grader_source_sha256():
    from code_golf_v1.taskset import CodeGolfTask
    return hashlib.sha256(Path(sys.modules[CodeGolfTask.__module__].__file__).read_bytes()).hexdigest()


def _check_run_contract(output, child_run_id, task_profile, model_profile="larger"):
    receipt = json.loads((Path(output) / "run.json").read_text())
    if receipt.get("child_run_id") != child_run_id:
        raise ValueError("Launcher receipt does not preserve the parent child identity")
    spec = model_profile_spec(model_profile)
    if receipt.get("model_profile") != model_profile or receipt.get("task_profile") != task_profile:
        raise ValueError("Launcher receipt does not match the requested model/task profile")
    required = {"run_rl.py", "workshop_code_task.py", "vendor-manifest.json", "harness-uv.lock", "connector_helpers.py",
                "tool-env.toml" if task_profile == "tools" else "transfer-env.toml"}
    if task_profile == "transfer":
        required.update({"transfer-tasks.json", "transfer-env-template.toml"})
    if model_profile == "tools17" and task_profile != "tools":
        raise ValueError("tools17 is restricted to the tools task profile")
    if model_profile in ("connector", "tools17"):
        lock_name = spec["lock"].name
        required.add(lock_name)
        lock = connector_asset_lock(model_profile)
        if receipt["model_asset_lock"] != lock:
            raise ValueError("Connector model asset lock differs from the requested lock")
        captured = Path(output) / "source" / lock_name
        if captured.read_bytes() != spec["lock"].read_bytes():
            raise ValueError("Captured connector asset lock changed")
        argv = receipt["command"]
        if argv.count("--fsdp-cpu-offload") != 1 or "--no-fsdp-cpu-offload" in argv:
            raise ValueError("Connector profile requires exactly one FSDP CPU offload flag")
        for flag, value in (("--hf-checkpoint", spec["checkpoint"]), ("--sglang-tokenizer-path", spec["alias"])):
            if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != str(value):
                raise ValueError("Connector model path differs: " + flag)
        if receipt["source_sha256"][lock_name] != hashlib.sha256(captured.read_bytes()).hexdigest():
            raise ValueError("Captured connector asset lock hash differs")
    sources = receipt["source_sha256"]
    if not required.issubset(sources) or any(not (Path(output) / "source" / name).is_file() for name in required):
        raise ValueError("Launcher did not capture the required task/config/module sources")
    return receipt


async def task_controls(task_file):
    """Run fixed correct/wrong/malformed/empty fixtures through the existing grader."""
    _require_runtime()
    from code_golf_v1.taskset import CodeGolfData, CodeGolfTask
    from types import SimpleNamespace
    from verifiers.v1.runtimes.subprocess import SubprocessConfig, SubprocessRuntime
    packet, digest, _ = read_task_packet(task_file)
    results = []
    for row in packet:
        task = CodeGolfTask(CodeGolfData(**row))
        reference_program = TRANSFER_REFERENCE_PROGRAMS[row["idx"]]
        fixtures = {"correct": "```python\n" + reference_program + "\n```",
                    "wrong": "```python\nprint(" + repr(row["expected"] + "__wrong__") + ")\n```",
                    "malformed": "```python\nthis is not valid Python(\n```", "empty": ""}
        scores = {}
        for name, reply in fixtures.items():
            runtime = SubprocessRuntime(SubprocessConfig())
            await runtime.start()
            try:
                trace = SimpleNamespace(last_reply=reply, metrics={})
                trace.metrics = await asyncio.wait_for(task.evaluate(trace, runtime), timeout=10)
                scores[name] = await task.correct(trace)
            finally:
                await runtime.stop()
        if scores != {"correct": 1.0, "wrong": 0.0, "malformed": 0.0, "empty": 0.0}:
            raise ValueError("Production reward controls failed: " + repr(scores))
        results.append({"idx": row["idx"], "name": row["name"], "scores": scores,
                        "reference_program_sha256": hashlib.sha256(reference_program.encode()).hexdigest()})
    read_task_packet(task_file, digest)
    result = {"task_sha256": digest, "all_controls_passed": True, "tasks": results,
              "scope": "Fixed reference programs for the prescribed three task IDs; prompt meaning requires human review",
              "grader_source_sha256": _grader_source_sha256()}
    target = Path(task_file).with_suffix(".controls.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    return result


def _run_command(argv, *, output, log_path, child_run_id, timeout_seconds, update):
    """Use the baseline recovery API and a parent-retained identity for every child."""
    from tools import runtime_identity as provenance
    env = dict(os.environ, WORKSHOP_CHILD_RUN_ID=child_run_id, WORKSHOP_RUNTIME_IDENTITY=json.dumps(provenance.current_identity()))
    env.pop("JUPYTER_TOKEN", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(ROOT)]])
    with Path(log_path).open("x") as log:
        process = None
        try:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + timeout_seconds
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Connector stage exceeded its deadline")
                update()
                time.sleep(1)
        except BaseException:
            if process is not None:
                if process.poll() is None:
                    try:
                        process.send_signal(signal.SIGINT)
                    except ProcessLookupError:
                        pass
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    pass
            recover_launcher(process, child_run_id, output, ROOT / ".cache/needs-cleanup")
            raise
    if process.returncode:
        recover_launcher(process, child_run_id, output, ROOT / ".cache/needs-cleanup")
        raise RuntimeError(f"Connector stage exited {process.returncode}; inspect {log_path} and interruption.json")


def run_connector(*, gpus, task_profile="tools", task_file=None, reward_key="correct", timeout_seconds=900, model_profile="larger",
                  progress_callback=None, plan_callback=None):
    """Run the frozen connector stages; callbacks optionally replace notebook display.

    The JSON-compatible plan is delivered before any stage starts and without
    creating its output directory. Progress stages name the active launch,
    inspect or regrade child; complete follows the existing evidence checks.
    """
    _require_runtime()
    for callback in (progress_callback, plan_callback):
        if callback is not None and not callable(callback):
            raise TypeError("Callbacks must be callable or None")
    spec = model_profile_spec(model_profile)
    if gpus not in (1, 2) or task_profile not in ("tools", "transfer") or reward_key != "correct":
        raise ValueError("Use one/two GPUs, tools/transfer tasks, and the correctness reward")
    if model_profile == "tools17" and task_profile != "tools":
        raise ValueError("tools17 is restricted to the tools task profile")
    if not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= 1800:
        raise ValueError("Use a positive connector deadline of at most 1800 seconds")
    extra = []
    if task_profile == "transfer":
        if task_file is None:
            raise ValueError("Supply the learner task file and run its production controls first")
        task_file = Path(task_file).resolve()
        controls_raw = task_file.with_suffix(".controls.json").read_bytes()
        controls = json.loads(controls_raw)
        packet, digest, _ = read_task_packet(task_file, controls["task_sha256"])
        expected = {"correct": 1.0, "wrong": 0.0, "malformed": 0.0, "empty": 0.0}
        if controls["all_controls_passed"] is not True or sorted((r["idx"], r["name"]) for r in controls["tasks"]) != sorted((r["idx"], r["name"]) for r in packet) or any(r["scores"] != expected for r in controls["tasks"]):
            raise ValueError("Missing or inconsistent production task controls")
        if any(row["reference_program_sha256"] != hashlib.sha256(TRANSFER_REFERENCE_PROGRAMS[row["idx"]].encode()).hexdigest() for row in controls["tasks"]):
            raise ValueError("Reference programs changed; rerun the production task controls")
        if controls["grader_source_sha256"] != _grader_source_sha256():
            raise ValueError("Production grader changed; rerun the task controls")
        extra = ["--task-file", str(task_file), "--task-sha256", digest]
    elif task_file is not None:
        raise ValueError("Task files are only accepted by the transfer profile")
    if progress_callback is None:
        from IPython.display import HTML, display
    name = os.environ.get("WORKSHOP_RUN_ID") or ("lab-" + uuid.uuid4().hex[:12])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid run ID")
    name += "-connector-" + task_profile
    output = ROOT / "artifacts" / name
    output.parent.mkdir(parents=True, exist_ok=True)
    child_run_id = uuid.uuid4().hex
    started = time.monotonic()
    panel = None
    if progress_callback is None:
        panel = display(HTML("Starting the production environment task."), display_id=True)
    def update():
        state = progress(output)
        if progress_callback is not None:
            progress_callback({"child_run_id": child_run_id, "stage": stage, "progress": dict(state),
                               "elapsed_seconds": time.monotonic() - started, "output": str(output)})
        else:
            panel.update(HTML(f'<p>Updates: {state["updates"]}/3; receiver version: {state["version"]}; '
                              f'elapsed: {time.monotonic()-started:.0f}s. Logs: artifacts/{html.escape(name)}</p>'))
    argv = [sys.executable, str(ENV_ROOT / "run_rl.py"), "--output", str(output), "--gpus", str(gpus),
            "--model-profile", model_profile, "--task-profile", task_profile] + extra
    stages = [("launch", argv),
              ("inspect", [sys.executable, str(ENV_ROOT / "inspect_run.py"), str(output), "--tokenizer",
                           str(spec["checkpoint"] / "tokenizer.json"), "--require-tools", "--output", str(output / "connector-evidence.json")]),
              ("regrade", [sys.executable, str(ENV_ROOT / "regrade.py"), str(output), "--output", str(output / "connector-regrade.json")])]
    if plan_callback is not None:
        plan_callback({"child_run_id": child_run_id, "command": list(argv), "output": str(output),
                       "timeout_seconds": timeout_seconds, "model_profile": model_profile, "task_profile": task_profile,
                       "schedule": "baseline", "gpus": gpus, "steps": 3})
    for stage, command in stages:
        remaining = timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Connector run and evidence checks exceeded their total deadline")
        _run_command(command, output=output, log_path=output.parent / (name + "-" + stage + ".log"),
                     child_run_id=child_run_id, timeout_seconds=remaining, update=update)
        if stage == "launch":
            _check_run_contract(output, child_run_id, task_profile, model_profile)
            if task_profile == "transfer":
                if controls["grader_source_sha256"] != _grader_source_sha256():
                    raise ValueError("Production grader changed after launch")
                (output / "transfer-controls.json").write_bytes(controls_raw)
    result = json.loads((output / "connector-evidence.json").read_text())
    if result["source_snapshot_verified"] is not True:
        raise ValueError("Inspector did not verify the captured source snapshot")
    regraded = json.loads((output / "connector-regrade.json").read_text())
    if not regraded["all_correctness_rewards_match"] or regraded["task_manifest_sha256"] != result["task_manifest_sha256"]:
        raise ValueError("Production regrade disagrees with the inspected task population")
    expected_files = {name: entry["sha256"] for name, entry in result["files"].items()}
    if {entry["file"]: entry["sha256"] for entry in regraded["files"]} != expected_files:
        raise ValueError("Production regrade did not cover the inspected sample files")
    result["notebook_call_seconds"] = time.monotonic() - started
    result["production_regrade_verified"] = True
    if task_profile == "transfer":
        result["task_controls_sha256"] = hashlib.sha256(controls_raw).hexdigest()
    (output / "connector-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if progress_callback is None:
        panel.update(HTML("Production run, tool-cycle check and independent correctness replay completed."))
    else:
        stage = "complete"
        try:
            update()
        except BaseException:
            recover_launcher(None, child_run_id, output, ROOT / ".cache/needs-cleanup")
            raise
    return result, output


def show_connector_trace(result, output, model_profile="larger"):
    """Display one actually completed correct cycle, not merely the first sample."""
    from IPython.display import HTML, display
    from tokenizers import Tokenizer
    from tools.sample_evidence import read_samples
    spec = importlib.util.spec_from_file_location("workshop_connector_inspector", ENV_ROOT / "inspect_run.py")
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    spec = model_profile_spec(model_profile)
    if result["model_profile"] != model_profile:
        raise ValueError("Trace model profile differs from the requested profile")
    tokenizer = Tokenizer.from_file(str(spec["checkpoint"] / "tokenizer.json"))
    selected = None
    for file in sorted((Path(output) / "samples").glob("rollout_[0-9]*.pt")):
        for sample in read_samples(file)["samples"]:
            ids = sample["tokens"][-sample["response_length"]:]
            spans = []
            for sampled, positions in itertools.groupby(range(len(ids)), key=lambda i: sample["loss_mask"][i]):
                positions = list(positions)
                start, end = positions[0], positions[-1] + 1
                spans.append({"sampled": bool(sampled), "start": start, "end": end,
                              "text": tokenizer.decode(ids[start:end], skip_special_tokens=False)})
            if inspector.completed_tool_cycle(sample, spans):
                selected = {"file": file.name, "sample_index": sample["index"], "spans": spans,
                            "rewards": sample["reward"], "policy_tokens": sum(sample["loss_mask"]),
                            "response_length": sample["response_length"], "weight_versions": sample["weight_versions"]}
                break
        if selected:
            break
    if selected is None:
        raise ValueError("No completed correct tool cycle was retained")
    print("Reward components:", selected["rewards"])
    print("Receiver versions:", result["receiver_versions"])
    print("Per-sample weight version:", selected["weight_versions"] or "unknown")
    for span in selected["spans"]:
        label = "Policy tokens; loss mask 1" if span["sampled"] else "Tool/context tokens; loss mask 0"
        display(HTML(f'<details open><summary>{label}, [{span["start"]}, {span["end"]})</summary><pre>' + html.escape(span["text"]) + "</pre></details>"))
    print("These three tasks are reused in training and evaluation; this measures the integration on those tasks.")
    return selected
