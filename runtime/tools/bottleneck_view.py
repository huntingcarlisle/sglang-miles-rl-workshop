"""Read-only timing, sampled-device, and length view for validated dense core runs.

The caller owns qualification and session selection. This module does not launch,
qualify, regrade, repair, or write a run. Metric emission times are not stage
boundaries, and inclusive timers must never be stacked into an E2E breakdown.
"""
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from . import sample_evidence
from . import summarize_run

MILES_COMMIT = "8e419cc739fb09b5f21085aeacc7f6fd951084e1"
CORE_MODEL = ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca")
NATIVE_SOURCES = {'timer': ('miles/utils/timer.py', '4ab9ac1c36ff29fb3dda3cf0bcd8c8242467093b4a4b42a8a9b6f168feca526f', 15, 64), 'defer': ('miles/utils/context_utils.py', 'a78c2ccc365119d0859764a533b4258c5f40888f396ab75c4b71d03f458a89d8', 4, 15), 'init_wait': ('miles/backends/fsdp_utils/actor.py', '24f9b11585a3f107e392b9a1893f0bf084919c6bd69cb621803b77859cdf8436', 40, 44), 'init_sleep': ('miles/backends/fsdp_utils/actor.py', '24f9b11585a3f107e392b9a1893f0bf084919c6bd69cb621803b77859cdf8436', 166, 171), 'train': ('miles/backends/training_utils/torch_native/actor.py', '46a999f490043f482b0fc0a55c8277d1db69060c5104db0b42007416d81b226d', 151, 355), 'perf': ('miles/backends/training_utils/metrics/perf.py', '5093820f47c9e0455119d23848aa615b9c1a6e77a67af9751c5fc3861eab8c6b', 14, 72), 'update': ('miles/backends/training_utils/torch_native/actor.py', '46a999f490043f482b0fc0a55c8277d1db69060c5104db0b42007416d81b226d', 355, 376), 'update_parts': ('miles/backends/training_utils/weight_update/updater.py', '914c183a71fc7ed7f17441fee4a77c7d0dabd10f5a26efb49ca351cf1fa49eed', 140, 196), 'rollout': ('miles/ray/rollout/rollout_executor.py', '5e0549e580a69d20b33d9be9f723b645ccee06539466255b59f570decb53f782', 276, 304), 'rollout_metrics': ('miles/ray/rollout/metrics.py', 'cb348e422785d53b5ece644ca0b52e62fc64e7ebcbdf1e1a44caf60885dcc9a5', 78, 101), 'sample': ('miles/utils/types.py', 'ece5659a9faf0cba2a938e0dd554682fed556182a54cadc287083a5b6b85a8e7', 166, 524)}
TIMER_DEFINITIONS = {
    "perf/step_time": {"label": "Native actor wait + train", "anchors": ["perf"], "relation": "Native sum of train_wait_time and train_time; not complete RL-step or launcher E2E time."},
    "perf/train_wait_time": {"label": "Actor interval outside train", "anchors": ["init_wait", "defer", "train", "timer"], "relation": "Starts after actor init, resumes after each train call; overlaps rollout/refit/offload work. First interval can include remaining startup and initial evaluation."},
    "perf/train_time": {"label": "Actor train call (inclusive)", "anchors": ["train"], "relation": "Contains data retrieval, log-prob computation, advantages, optimizer work, and bookkeeping."},
    "perf/log_probs_time": {"label": "Actor log-prob forward (inside train)", "anchors": ["train"], "relation": "Nested within train_time; not an additional E2E phase."},
    "perf/actor_train_time": {"label": "Actor optimizer work (inside train)", "anchors": ["train"], "relation": "Forward/backward and optimizer work nested within train_time."},
    "perf/rollout_time": {"label": "Rollout executor work", "anchors": ["rollout", "rollout_metrics"], "relation": "Executor elapsed time through debug-sample saving; includes generation/reward orchestration. Separate process/window, not decode-only or CPU-tool time."},
    "perf/update_weights_time": {"label": "Actor weight update (inclusive)", "anchors": ["update", "perf"], "relation": "Accumulated actor timer since its prior perf flush; usually the publication before the reported train step. Includes implementation/finalization; overlaps actor wait."},
    "perf/update_weights_implementation_time": {"label": "Weight stream implementation (inside update)", "anchors": ["update_parts"], "relation": "Nested within update_weights_time; includes bucket iteration, sending, and barriers."},
    "perf/finalize_and_resume_engines_time": {"label": "Engine finalization (inside update)", "anchors": ["update_parts"], "relation": "Nested within update_weights_time; finalization, version publication, resume, and barriers."},
    "perf/sleep_time": {"label": "Actor sleep calls", "anchors": ["init_sleep", "train", "perf"], "relation": "Accumulated since prior actor perf flush. Initial offload runs before the first train_wait starts; later calls can overlap actor wait. Not CPU tool execution."},
    "perf/wake_up_time": {"label": "Actor wake-up calls", "anchors": ["train", "perf"], "relation": "Accumulated since prior actor perf flush; may restore training state to device. Occurs before entering timed train; overlaps actor wait."},
}
REQUIRED_ACTOR = ("perf/step_time", "perf/train_wait_time", "perf/train_time", "perf/log_probs_time", "perf/actor_train_time")


class BottleneckEvidenceError(ValueError):
    """Missing, unsupported, inconsistent, or changing input; never partial success."""
    def __init__(self, code, message):
        self.code = code
        super().__init__(code + ": " + message)


def _require(ok, code, message):
    if not ok:
        raise BottleneckEvidenceError(code, message)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "invalid_json", "Duplicate JSON key: " + key)
            result[key] = value
        return result
    def nonfinite(value):
        raise BottleneckEvidenceError("invalid_json", "Nonfinite JSON: " + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)


def _tick(value):
    stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(stamp.tzinfo is not None, "time_window", "Timezone required")
    return stamp.astimezone(dt.timezone.utc)


def _number(value, label, *, maximum=None):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             "invalid_number", "Invalid " + label)
    _require(maximum is None or value <= maximum, "invalid_number", "Out of range " + label)
    return value


def _flag(argv, name):
    _require(type(argv) is list and argv.count(name) == 1, "unsupported_profile", "Missing/repeated " + name)
    return argv[argv.index(name) + 1]


def _profile(receipt, *, legacy=False):
    argv = receipt["command"]
    _require((legacy and "schedule" not in receipt) or (not legacy and receipt.get("schedule") == "baseline"), "unsupported_profile",
             "Explicit baseline schedule required; historical missing fields are not inferred")
    _require(type(argv) is list and len(argv) > 2 and all(type(item) is str for item in argv)
             and Path(argv[1]).name == "train.py", "unsupported_profile", "Synchronous train.py required")
    value_flags = {"--" + name for name in ("train-backend hf-checkpoint actor-num-nodes actor-num-gpus-per-node "
        "num-gpus-per-node rollout-num-gpus-per-engine prompt-data input-key label-key apply-chat-template-kwargs "
        "rm-type num-rollout rollout-batch-size n-samples-per-prompt global-batch-size rollout-max-response-len "
        "rollout-temperature eval-interval eval-prompt-data n-samples-per-eval-prompt eval-max-response-len "
        "eval-temperature eval-top-k advantage-estimator kl-loss-coef kl-coef entropy-coef eps-clip eps-clip-high "
        "optimizer lr lr-decay-style weight-decay adam-beta1 adam-beta2 attn-implementation max-tokens-per-gpu "
        "update-weight-buffer-size sglang-mem-fraction-static sglang-attention-backend sglang-chunked-prefill-size "
        "seed rollout-seed save-debug-rollout-data save-debug-event-data").split()}
    bool_flags = {"--" + name for name in ("apply-chat-template rollout-shuffle gradient-checkpointing "
                                          "use-dynamic-batch-size log-inference-engine-weight-checksums").split()}
    optional_values = {"--rollout-num-gpus", "--tb-project-name", "--tb-experiment-name"}
    optional_bools = {"--colocate", "--use-tensorboard"}
    seen, cursor = set(), 2
    while cursor < len(argv):
        flag = argv[cursor]
        _require(flag in value_flags | bool_flags | optional_values | optional_bools and flag not in seen,
                 "unsupported_profile", "Unsupported/repeated baseline argument: " + flag)
        seen.add(flag)
        size = 2 if flag == "--eval-prompt-data" else (1 if flag in value_flags | optional_values else 0)
        _require(cursor + size < len(argv) and all(not value.startswith("--") for value in argv[cursor+1:cursor+size+1]),
                 "unsupported_profile", "Missing argument value for " + flag)
        cursor += size + 1
    _require(value_flags | bool_flags <= seen, "unsupported_profile", "Incomplete core baseline argument set")
    for flag, value in (("--train-backend", "fsdp"), ("--actor-num-nodes", "1"),
                        ("--actor-num-gpus-per-node", "1"), ("--rollout-num-gpus-per-engine", "1"),
                        ("--rm-type", "math"), ("--advantage-estimator", "grpo"),
                        ("--input-key", "messages"), ("--label-key", "label")):
        _require(_flag(argv, flag) == value, "unsupported_profile", "Unsupported " + flag)
    count = _flag(argv, "--num-gpus-per-node")
    _require(count in ("1", "2"), "unsupported_profile", "Exactly one or two GPUs required")
    if count == "1":
        _require(argv.count("--colocate") == 1 and "--rollout-num-gpus" not in argv,
                 "unsupported_profile", "One-GPU core requires colocation without a split allocation")
    else:
        _require("--colocate" not in argv and _flag(argv, "--rollout-num-gpus") == "1",
                 "unsupported_profile", "Two-GPU core requires the synchronous split allocation")
    unsupported = ("--fully-async", "--partial-rollout", "--custom-", "--load", "--resume",
                   "--async-", "--max-weight-staleness", "--use-rollout-logprobs", "--offload", "--start-rollout-id",
                   "--update-weight-transfer-mode", "--update-weights-interval", "--pause-generation-mode")
    _require(not any(item.startswith(unsupported) for item in argv), "unsupported_profile",
             "Async/custom/resumed or altered scheduling paths require another evidence contract")
    _require(not legacy or count == "2", "unsupported_profile", "Legacy adapter is restricted to two-GPU split references")
    return {"name": "one-gpu-colocated-sync" if count == "1" else "two-gpu-split-sync",
            "gpu_count": int(count), "schedule": "baseline", "driver": "train.py",
            "schedule_evidence": "source-derived from pinned synchronous driver and recorded argv; absent in legacy receipt" if legacy else "explicit run.json schedule"}


def _gpu_uuid(value):
    match = re.fullmatch(r"(?:GPU-)?([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})", value) if type(value) is str else None
    _require(match is not None, "gpu_identity", "Complete physical GPU UUID required; abbreviated and MIG identities are unsupported")
    return "GPU-" + match.group(1).lower()


def _device_inventory(hardware, count):
    """Join observed CUDA UUIDs to observed NVML indices, never by ordinal."""
    cuda, driver = hardware["gpu_inventory"], hardware["driver_inventory"]
    _require(type(hardware["gpu_count"]) is int and hardware["gpu_count"] == count
             and type(cuda) is list and type(driver) is list and len(cuda) == len(driver) == count,
             "gpu_identity", "Recipe, CUDA, and driver inventory populations differ")
    cuda_by_uuid, ordinals = {}, set()
    for row in cuda:
        _require(type(row) is dict and type(row["index"]) is int and row["index"] in range(count)
                 and row["index"] not in ordinals, "gpu_identity", "Invalid/repeated observed CUDA ordinal")
        identity = _gpu_uuid(row["uuid"])
        _require(identity not in cuda_by_uuid and type(row["name"]) is str and bool(row["name"])
                 and type(row["total_memory_bytes"]) is int and row["total_memory_bytes"] > 0,
                 "gpu_identity", "Duplicate UUID or malformed CUDA device observation")
        ordinals.add(row["index"])
        cuda_by_uuid[identity] = row
    devices, seen_uuids = {}, set()
    for row in driver:
        _require(type(row) is str, "gpu_identity", "Malformed driver inventory row")
        columns = next(csv.reader([row], skipinitialspace=True))
        _require(len(columns) == 3, "gpu_identity", "Driver inventory must contain index, UUID, and version")
        index, raw_uuid, version = [value.strip() for value in columns]
        _require(re.fullmatch(r"0|[1-9][0-9]*", index) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version),
                 "gpu_identity", "Malformed NVML index or driver version")
        identity = _gpu_uuid(raw_uuid)
        _require(index not in devices and identity not in seen_uuids and identity in cuda_by_uuid,
                 "gpu_identity", "Duplicate or unselected NVML identity")
        selected = cuda_by_uuid[identity]
        devices[index] = {"nvml_index": int(index), "uuid": identity, "cuda_ordinal": selected["index"],
                          "name": selected["name"], "total_memory_bytes": selected["total_memory_bytes"],
                          "driver_version": version}
        seen_uuids.add(identity)
    _require(seen_uuids == set(cuda_by_uuid), "gpu_identity", "NVML UUID set differs from selected CUDA UUID set")
    return devices


def _files(root, steps):
    expected = {"rollout_eval_0.pt", f"rollout_eval_{steps-1}.pt", *(f"rollout_{i}.pt" for i in range(steps))}
    _require({p.name for p in (root / "samples").glob("*.pt")} == expected,
             "sample_population", "Missing or extra sample files")
    event_files = sorted((root / "events").glob("*.jsonl"))
    _require(bool(event_files), "missing_data", "No native events")
    files = [root / name for name in ("run.json", "gpu.csv", "data/train.jsonl", "data/test.jsonl", "data/rendered-prompts.json")]
    files += event_files + [root / "samples" / name for name in sorted(expected)]
    if (root / "sample-evidence.json").exists():
        files.append(root / "sample-evidence.json")
    for path in files:
        _require(path.is_file(), "missing_data", "Missing input: " + str(path.relative_to(root)))
        _require(not path.is_symlink() and path.resolve().is_relative_to(root), "unsafe_path", "Linked/escaped input")
    return files, event_files


def _read_events(root, paths, start, end, child):
    events, seen, observed_child = [], set(), False
    for path in paths:
        digest = _digest(path)
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            event = _json(line)
            key = json.dumps(event, sort_keys=True, separators=(",", ":"))
            _require(key not in seen, "duplicate_event", "Repeated native event")
            seen.add(key)
            tick = _tick(event["timestamp"])
            _require(start <= tick <= end, "time_window", "Native event outside this training-process window")
            _require("failure" not in event["type"], "failed_run", "Native failure event")
            if event["type"] == "env_report":
                value = event["report"]["process"]["env_vars"].get("WORKSHOP_CHILD_RUN_ID")
                if value is not None:
                    _require(value == child, "mixed_identity", "Event child identity differs from run")
                    observed_child = True
            ref = {"file": str(path.relative_to(root)), "line": line_number, "sha256": digest,
                   "timestamp": event["timestamp"], "source": event["source"]}
            events.append((event, ref, tick))
    _require(observed_child, "missing_identity", "No native event confirms the run child identity")
    return sorted(events, key=lambda item: item[2])


def _metric_rows(events, key, component, step_key, expected):
    found = {}
    for event, ref, tick in events:
        if event["type"] != "metric" or key not in event["metrics"]:
            continue
        _require(event["source"]["component"] == component, "metric_source", "Wrong source for " + key)
        metrics = event["metrics"]
        step = metrics[step_key]
        _require(type(step) is int and step in expected, "metric_population", "Unexpected metric step")
        _require(step not in found, "duplicate_metric", "Repeated " + key + " at step " + str(step))
        found[step] = (metrics, ref, tick)
    _require(set(found) == set(expected), "missing_metric", "Incomplete " + key + " population")
    return found


def _statistics(values):
    return {"count": len(values), "min": min(values), "median": statistics.median(values),
            "mean": statistics.mean(values), "max": max(values)}


def _timing(actor, rollout, steps):
    rows = []
    for step in range(steps):
        metrics, actor_ref, _ = actor[step]
        roll, roll_ref, _ = rollout[step]
        for key in REQUIRED_ACTOR:
            _require(key in metrics, "missing_metric", "Missing " + key)
        values = {key: _number(metrics[key], key) for key in TIMER_DEFINITIONS if key in metrics}
        values["perf/rollout_time"] = _number(roll["perf/rollout_time"], "rollout timer")
        _require(math.isclose(values["perf/step_time"], values["perf/train_time"] + values["perf/train_wait_time"], rel_tol=1e-9, abs_tol=1e-6),
                 "timer_contract", "Native step formula disagrees")
        for child, parent in (("perf/log_probs_time", "perf/train_time"), ("perf/actor_train_time", "perf/train_time"),
                              ("perf/update_weights_implementation_time", "perf/update_weights_time"),
                              ("perf/finalize_and_resume_engines_time", "perf/update_weights_time")):
            if child in values and parent in values:
                _require(values[child] <= values[parent] + 1e-6, "timer_contract", "Nested timer exceeds parent")
        rows.append({"step": step, "seconds": values, "actor_event": actor_ref, "rollout_event": roll_ref,
                     "missing_optional": sorted(set(TIMER_DEFINITIONS) - set(values))})
    summaries = {}
    for key in TIMER_DEFINITIONS:
        values = [row["seconds"][key] for row in rows if key in row["seconds"]]
        summaries[key] = {"status": "complete" if len(values) == steps else "missing_or_partial",
                          **(_statistics(values) if values else {"count": 0})}
    return {"units": "seconds", "rows": rows, "summary": summaries, "definitions": json.loads(json.dumps(TIMER_DEFINITIONS)),
            "additivity": "Do not sum across timer columns. Nested and cross-process timers overlap. Native step_time is only its source-defined wait+train formula.",
            "timestamp_scope": "Metric emission timestamps are not precise phase start/end boundaries.",
            "first_step_scope": "First actor wait begins after actor initialization and can include remaining setup and initial evaluation; it is not steady-state rollout latency.",
            "unavailable": ["exclusive E2E phase breakdown", "CPU tool time", "exact phase-aligned GPU activity", "final post-training refit cost from these actor perf rows"]}


def _memory(root, start, process_end, finished, final_eval, inventory):
    per_device = {index: [] for index in inventory}
    with (root / "gpu.csv").open() as stream:
        for number, row in enumerate(csv.reader(stream), 1):
            _require(len(row) == 4 and row[1].strip() in inventory, "gpu_population", "Unknown NVML device or malformed four-column observation")
            points = per_device[row[1].strip()]
            tick = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc)
            _require(start <= tick <= finished, "time_window", "GPU observation outside the run window")
            _require(not points or tick > points[-1][0], "duplicate_or_unordered_gpu", "Each device's timestamps must increase strictly")
            memory = _number(float(row[2]), "GPU memory")
            utilization = _number(float(row[3]), "GPU utilization", maximum=100)
            points.append((tick, {"line": number, "timestamp": tick.isoformat(), "elapsed_seconds": (tick-start).total_seconds(),
                                  "memory_mib": memory, "utilization_percent": utilization,
                                  "after_final_eval": tick > final_eval}))
    devices = {}
    for index, points in per_device.items():
        observed = _device_memory(root, start, process_end, final_eval, index, points)
        observed.update(inventory[index])
        devices[inventory[index]["uuid"]] = observed
    result = {"devices": devices, "device_count": len(devices),
              "selected_cuda_uuids": [row["uuid"] for row in sorted(inventory.values(), key=lambda row: row["cuda_ordinal"])],
              "identity_anchor": {"file": "run.json", "sha256": _digest(root / "run.json"),
                                  "json_pointers": ["/hardware/gpu_inventory", "/hardware/driver_inventory"]},
              "aggregation": "No device role, combined memory, or averaged utilization is inferred."}
    if len(devices) == 1:
        result.update(next(iter(devices.values())))
    return result


def _device_memory(root, start, process_end, final_eval, index, points):
    _require(len(points) >= 2, "gpu_coverage", "Too few GPU samples for NVML device " + index)
    _require(points[0][0] <= start + dt.timedelta(seconds=2) and points[-1][0] >= process_end - dt.timedelta(seconds=1),
             "gpu_coverage", "GPU sample boundaries are incomplete")
    gaps = [(b[0]-a[0]).total_seconds() for a, b in zip(points, points[1:])]
    active_gaps = [(b[0]-a[0]).total_seconds() for a, b in zip(points, points[1:]) if a[0] < final_eval and b[0] > start]
    _require(active_gaps and max(active_gaps) <= 1.0, "gpu_coverage", "GPU sample gap exceeds one second through final evaluation")
    active = [row for tick, row in points if tick <= final_eval]
    _require(bool(active), "missing_data", "No GPU observations through final evaluation")
    return {"device": index, "observations": [row for _, row in points], "file": "gpu.csv", "sha256": _digest(root / "gpu.csv"),
            "samples_through_final_eval": len(active), "samples_after_final_eval": len(points)-len(active),
            "max_gap_seconds": max(gaps), "max_gap_through_final_eval_seconds": max(active_gaps),
            "sampled_peak_memory_mib_through_final_eval": max(row["memory_mib"] for row in active),
            "sampled_peak_memory_mib_full_recording": max(row["memory_mib"] for _, row in points),
            "zero_utilization_readings_through_final_eval": sum(row["utilization_percent"] == 0 for row in active),
            "measurement_anchor": {"repo": "sglang-miles-workshop", "commit": "e6ca213f776b716992b0f75583f6220145c6badd", "path": "tools/launch.py", "lines": [203, 238],
                                   "sha256": "c44f2bcb24cb8bd3d1305dfd3dbc5d242cb1bb0b9b8cf81b6c947d1d8c8273aa"},
            "limits": ["Sampled device memory is not an exact allocator peak.", "Zero utilization readings do not prove the whole interval was idle.", "No per-phase attribution, device role, or CPU-tool timing is inferred."]}


def _lengths(root, steps, rollout, evaluations):
    rows = []
    names = [(f"rollout_{step}.pt", "training", step, rollout[step]) for step in range(steps)]
    names += [(f"rollout_eval_{step}.pt", label, step, event) for label, step, event in
              (("baseline_evaluation", 0, evaluations[0]), ("final_evaluation", steps-1, evaluations[steps-1]))]
    for filename, population, step, (metrics, ref, _) in names:
        samples = sample_evidence.read_samples(root / "samples" / filename)["samples"]
        indices, lengths, statuses = set(), [], {}
        for sample in samples:
            index, length = sample["index"], sample["response_length"]
            _require(type(index) is int and index >= 0 and index not in indices, "duplicate_sample", "Invalid/repeated sample index")
            _require(type(length) is int and 0 <= length <= len(sample["tokens"]), "invalid_length", "Invalid response token length")
            _require(sample["non_generation_time"] == 0, "unsupported_profile", "Tool/non-generation timing is outside dense-core scope")
            indices.add(index); lengths.append(length)
            statuses[sample["status"]] = statuses.get(sample["status"], 0) + 1
        stats = _statistics(lengths)
        prefix = "rollout/response_len/" if population == "training" else "eval/gsm8k/response_len/"
        for field in ("min", "median", "mean", "max"):
            _require(prefix+field in metrics, "missing_metric", "Missing native response-length statistic")
            _require(math.isclose(_number(metrics[prefix+field], prefix+field), stats[field], rel_tol=1e-9, abs_tol=1e-6),
                     "length_mismatch", "Sample lengths disagree with native metric")
        rows.append({"population": population, "step": step, "lengths_tokens": lengths, "statistics": stats,
                     "statuses": statuses, "file": "samples/"+filename, "sha256": _digest(root / "samples" / filename),
                     "event": ref, "anchors": ["sample", "rollout_metrics"]})
    return {"unit": "response tokens", "populations": rows,
            "scope": "All stored completed and truncated responses; training and both evaluations remain separate. No failed/truncated sample is removed to improve the picture."}


def build_view(run_directory, *, evidence_mode, expected_child_run_id=None):
    """Return notebook data; fail explicitly on unsupported/incomplete evidence.

    ``current-session`` requires the caller's selected child ID. That check does
    not discover a current session: the caller must bind its qualified session.
    ``recorded-reference`` is labeled as retained evidence, never a new run.
    """
    _require(evidence_mode in ("recorded-reference", "current-session"), "evidence_mode", "Declare recorded-reference or current-session")
    return _build_view(run_directory, evidence_mode=evidence_mode, expected_child_run_id=expected_child_run_id)


def build_legacy_reference(run_directory, *, qualification_path, expected_qualification_sha256, expected_run_json_sha256):
    """Explicit recorded-only adapter; never relax the current-session path.

    Caller supplies already reviewed hashes, not hashes discovered by this call.
    The original qualified core summary must reproduce exactly from raw bytes.
    """
    try:
        path = Path(qualification_path)
        _require(path.is_file() and not path.is_symlink(), "unsafe_path", "Real qualification file required")
        for value in (expected_qualification_sha256, expected_run_json_sha256):
            _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "legacy_binding", "Exact reviewed SHA256 required")
        raw = path.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == expected_qualification_sha256, "legacy_binding", "Qualification hash differs")
        qualification = _json(raw)
        _require(qualification["status"] == "passed" and qualification["gpu_count"] == 2
                 and qualification["notebook"]["status"] == "passed", "legacy_binding", "Passed two-GPU notebook qualification required")
        legacy = {"qualification": qualification, "path": path.resolve(), "sha256": expected_qualification_sha256,
                  "run_json_sha256": expected_run_json_sha256}
        report = _build_view(run_directory, evidence_mode="qualified-legacy-reference", legacy=legacy)
        _require(_digest(path) == expected_qualification_sha256, "input_changed", "Qualification changed while reading")
        return report
    except BottleneckEvidenceError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        raise BottleneckEvidenceError("invalid_or_missing_data", str(error)) from error


def _build_view(run_directory, *, evidence_mode, expected_child_run_id=None, legacy=None):
    try:
        raw_root = Path(run_directory)
        _require(raw_root.is_dir() and not raw_root.is_symlink(), "unsafe_path", "Explicit real run directory required")
        root = raw_root.resolve()
        _require(evidence_mode != "current-session" or expected_child_run_id is not None, "missing_identity", "Current session requires a caller-bound child ID")
        receipt_raw = (root / "run.json").read_bytes()
        receipt = _json(receipt_raw)
        if legacy is not None:
            _require(evidence_mode == "qualified-legacy-reference" and expected_child_run_id is None,
                     "legacy_binding", "Legacy reference cannot be a current session")
            _require(hashlib.sha256(receipt_raw).hexdigest() == legacy["run_json_sha256"], "legacy_binding", "Legacy receipt hash differs")
            _require(receipt["image_id"] == legacy["qualification"]["image_id"], "legacy_binding", "Legacy runtime differs from qualification")
        child = receipt["child_run_id"]
        _require(isinstance(child, str) and re.fullmatch(r"[0-9a-f]{32}", child), "mixed_identity", "Invalid child ID")
        _require(expected_child_run_id is None or expected_child_run_id == child, "mixed_identity", "Caller-bound child ID differs")
        argv = receipt["command"]
        _require(receipt["miles_commit"] == MILES_COMMIT and receipt["model_profile"] == "core",
                 "unsupported_profile", "Only pinned dense-core baseline runs are supported")
        profile = _profile(receipt, legacy=legacy is not None)
        inventory = _device_inventory(receipt["hardware"], profile["gpu_count"])
        model = [row for row in receipt["model_asset_lock"] if row["name"] == "model"]
        _require(len(model) == 1 and (model[0]["repo_id"], model[0]["revision"]) == CORE_MODEL,
                 "unsupported_profile", "Only the frozen dense 0.6B core model is supported")
        steps = int(_flag(argv, "--num-rollout"))
        _require(2 <= steps <= 10000, "unsupported_profile", "At least two declared steps required")
        _require(receipt["gpu_idle_after_cleanup"] is True, "failed_run", "Cleanup was not verified")
        identity = receipt.get("runtime_identity", {"kind": "docker-config-id", "value": receipt["image_id"]})
        _require(type(identity) is dict and set(identity) == {"kind", "value"} and identity["kind"] in ("docker-config-id", "packaged-content-sha256")
                 and isinstance(identity["value"], str) and re.fullmatch(r"sha256:[0-9a-f]{64}", identity["value"]), "mixed_identity", "Invalid runtime identity")
        _require(receipt["image_id"] == (identity["value"] if identity["kind"] == "docker-config-id" else None), "mixed_identity", "Runtime identity fields disagree")
        files, event_files = _files(root, steps)
        before = {str(path.relative_to(root)): _digest(path) for path in files}
        _require(before["run.json"] == hashlib.sha256(receipt_raw).hexdigest(), "input_changed", "Receipt changed during initial read")
        start, process_end, finished = map(_tick, (receipt["started_at"], receipt["training_process_finished_at"], receipt["finished_at"]))
        _require(start < process_end <= finished, "time_window", "Invalid run chronology")
        events = _read_events(root, event_files, start, process_end, child)
        actor = _metric_rows(events, "perf/train_time", "actor", "rollout/step", range(steps))
        rollout = _metric_rows(events, "perf/rollout_time", "rollout_executor", "rollout/step", range(steps))
        evaluations = _metric_rows(events, "eval/gsm8k", "rollout_executor", "eval/step", (0, steps-1))
        _require(evaluations[0][2] < rollout[0][2] and actor[steps-1][2] < evaluations[steps-1][2], "time_window", "Evaluation boundaries do not bracket training")
        for step in range(steps):
            _require(rollout[step][2] < actor[step][2], "time_window", "Baseline rollout must precede actor metrics")
            if step:
                _require(actor[step-1][2] < rollout[step][2], "time_window", "Overlapping/reordered baseline steps")
        timing = _timing(actor, rollout, steps)
        memory = _memory(root, start, process_end, finished, evaluations[steps-1][2], inventory)
        if profile["gpu_count"] == 1:
            memory["mean_of_utilization_readings_through_final_eval_percent"] = statistics.mean(
                row["utilization_percent"] for row in memory["observations"] if not row["after_final_eval"])
            memory["legacy_mean_scope"] = "One-device compatibility field only; mean of readings, not time-integrated activity. Not rendered or combined across devices."
        validation = summarize_run.summarize(root)
        if legacy is not None:
            _require(validation == legacy["qualification"]["runs"]["core"], "legacy_binding", "Recomputed raw core summary differs from original qualification")
        lengths = _lengths(root, steps, rollout, evaluations)
        after_files, after_events = _files(root, steps)
        after = {str(path.relative_to(root)): _digest(path) for path in after_files}
        _require(before == after and event_files == after_events, "input_changed", "Inputs changed while reading")
        return {"schema_version": 2, "kind": "dense-core-bottleneck-view", "status": "raw_evidence_validated", "profile": profile,
                "evidence_mode": evidence_mode, "display_label": "RECORDED qualified legacy reference (source-derived schedule)" if legacy is not None else ("RECORDED retained reference" if evidence_mode == "recorded-reference" else "Caller-bound current session"),
                "legacy_reference": None if legacy is None else {"qualification_path": str(legacy["path"]),
                    "qualification_sha256": legacy["sha256"], "run_json_sha256": legacy["run_json_sha256"],
                    "original_core_summary_reproduced": True, "schedule_field_observed": False,
                    "schedule_derivation": "Pinned train.py rejects fully_async and awaits rollout, actor train, and weight update; recorded baseline argv has no alternative schedule flags.",
                    "source_anchor": {"repo": "radixark/miles", "commit": MILES_COMMIT, "path": "train.py", "lines": [24, 180],
                                      "sha256": "bc4185977376bd101a773c1eb39d0438d727da8ababd67f91060f5d4c14f5b44"}},
                "binding": {"child_run_id": child, "runtime_identity": identity, "miles_commit": MILES_COMMIT, "run_directory": str(root)},
                "windows": {"launcher_started_at": start.isoformat(), "training_process_finished_at": process_end.isoformat(),
                            "launcher_finished_at": finished.isoformat(), "final_eval_metric_at": evaluations[steps-1][2].isoformat(),
                            "launcher_wall_seconds": (finished-start).total_seconds()},
                "timing": timing, "sampled_gpu": memory, "response_lengths": lengths,
                "source_sha256": before, "reader_sha256": {"bottleneck_view.py": _digest(Path(__file__)),
                    "sample_evidence.py": _digest(Path(sample_evidence.__file__)), "summarize_run.py": _digest(Path(summarize_run.__file__))},
                "native_sources": {name: {"repo": "radixark/miles", "commit": MILES_COMMIT, "path": value[0], "sha256": value[1], "lines": list(value[2:])} for name, value in NATIVE_SOURCES.items()},
                "validation": {"steps": validation["steps"], "sample_files": len(validation["sample_evidence"]["files"]),
                               "production_rewards_regraded": validation["production_rewards_regraded"]},
                "workshop_qualified": False,
                "limits": ["Caller must select a qualified core run and bind the current session; this view does not grant qualification.",
                           "No additive E2E phase chart, causal bottleneck attribution, idle-time proof, or CPU-tool-time inference is provided."]}
    except BottleneckEvidenceError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        raise BottleneckEvidenceError("invalid_or_missing_data", str(error)) from error


def notebook_view(report, output_directory, *, identify_devices=True):
    """Export a report and scientific PNG to a fresh directory, never into a run.

    Returns a flat file/hash map and timer-table rows for the notebook's existing
    display machinery. Matplotlib is imported only for this explicit export.
    """
    _require(report["kind"] == "dense-core-bottleneck-view" and report["status"] == "raw_evidence_validated",
             "invalid_report", "Expected a successfully validated bottleneck view")
    output = Path(output_directory)
    run_root = Path(report["binding"]["run_directory"]).resolve()
    _require(not output.exists() and not output.is_symlink(), "output_exists", "Use a fresh export directory")
    _require(not output.resolve().is_relative_to(run_root), "unsafe_output", "Exports must not change the input run")
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise BottleneckEvidenceError("missing_plot_dependency", "Matplotlib is required for PNG export") from error
    devices = sorted(report["sampled_gpu"]["devices"].values(), key=lambda row: row["nvml_index"])
    figure = Figure(figsize=(12 if len(devices) == 2 else 10, 7), dpi=140)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(devices), sharex=True, sharey="row", squeeze=False)
    final_eval = (_tick(report["windows"]["final_eval_metric_at"]) - _tick(report["windows"]["launcher_started_at"])).total_seconds()
    for column, device in enumerate(devices):
        observations = device["observations"]
        times = [row["elapsed_seconds"] for row in observations]
        axes[0, column].plot(times, [row["memory_mib"] for row in observations], color="#176b89", linewidth=1.0)
        label = f"NVML {device['nvml_index']} | observed CUDA {device['cuda_ordinal']}"
        if identify_devices:
            label += "\n" + device["uuid"]
        axes[0, column].set_title(label, fontsize=8)
        axes[0, column].set_ylabel("Sampled device memory (MiB)")
        axes[0, column].set_ylim(bottom=0)
        axes[1, column].plot(times, [row["utilization_percent"] for row in observations], color="#8555a3", linewidth=0.9)
        axes[1, column].set_ylabel("GPU utilization reading (%)")
        axes[1, column].set_ylim(-2, 102)
        axes[1, column].set_xlabel("Seconds since launcher start")
        for axis in axes[:, column]:
            axis.axvline(final_eval, color="#666666", linestyle="--", linewidth=0.8, label="Final evaluation metric")
            axis.grid(alpha=0.18)
    memory_max = max(row["memory_mib"] for device in devices for row in device["observations"])
    axes[0, 0].set_ylim(0, max(1.0, memory_max * 1.05))
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.99, 0.965), fontsize=8)
    figure.suptitle(report["display_label"] + " | " + report["binding"]["child_run_id"], fontsize=11)
    figure.text(0.02, 0.018, "Sampled memory is not model-state size or an exact peak. Zero utilization readings do not establish interval idleness.", fontsize=8)
    figure.tight_layout(rect=(0, 0.045, 1, 0.925))
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    output.mkdir(parents=True, exist_ok=False)
    json_path = output / "bottleneck-report.json"
    with json_path.open("xb") as stream:
        stream.write(raw)
    image_path = output / "sampled-memory-activity.png"
    figure.savefig(image_path, format="png", dpi=140,
                   metadata={"Description": report["display_label"] + "; child=" + report["binding"]["child_run_id"]})
    figure.clear()
    timer_table = []
    for metric, definition in report["timing"]["definitions"].items():
        summary = report["timing"]["summary"][metric]
        first = report["timing"]["rows"][0]["seconds"].get(metric)
        timer_table.append({"metric": metric, "label": definition["label"], "observed_steps": summary["count"],
                            "status": summary["status"], "first_step_seconds": first,
                            "median_seconds": summary.get("median"), "mean_seconds": summary.get("mean"),
                            "scope": definition["relation"]})
    length_table = []
    for population in ("training", "baseline_evaluation", "final_evaluation"):
        populations = [row for row in report["response_lengths"]["populations"] if row["population"] == population]
        lengths = [value for row in populations for value in row["lengths_tokens"]]
        stats = _statistics(lengths)
        length_table.append({"population": population, "source_files": len(populations), "samples": stats["count"],
                             "completed": sum(row["statuses"].get("completed", 0) for row in populations),
                             "truncated": sum(row["statuses"].get("truncated", 0) for row in populations),
                             "min_tokens": stats["min"], "median_tokens": stats["median"],
                             "mean_tokens": stats["mean"], "max_tokens": stats["max"]})
    return {"kind": "bottleneck-notebook-export", "evidence_mode": report["evidence_mode"],
            "output_directory": str(output.resolve()),
            "display_label": report["display_label"], "child_run_id": report["binding"]["child_run_id"],
            "files": {path.name: {"sha256": _digest(path), "bytes": path.stat().st_size} for path in (json_path, image_path)},
            "figure": image_path.name, "timer_table": timer_table, "response_length_table": length_table,
            "device_table": [{key: device[key] for key in ("uuid", "nvml_index", "cuda_ordinal",
                              "samples_through_final_eval", "samples_after_final_eval",
                              "sampled_peak_memory_mib_through_final_eval", "sampled_peak_memory_mib_full_recording",
                              "max_gap_through_final_eval_seconds")} for device in devices],
            "matplotlib_version": matplotlib.__version__,
            "interpretation": "Largest reported timer is not proof of a critical-path bottleneck; columns are inclusive/overlapping, not additive stage fractions."}
