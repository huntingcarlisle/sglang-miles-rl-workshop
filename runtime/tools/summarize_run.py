#!/usr/bin/env python3
"""Summarize a completed diagnostic run; this is not workshop qualification."""
import argparse
import csv
import datetime
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .sample_evidence import inspect_samples
else:
    from sample_evidence import inspect_samples


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(root):
    receipt = json.loads((root / "run.json").read_text())
    require(receipt["exit_code"] == 0 and "error" not in receipt, "driver did not complete cleanly")
    require(not receipt["cleanup_errors"], "cleanup failed")
    steps = int(receipt["command"][receipt["command"].index("--num-rollout") + 1])
    events = []
    provenance = {}
    for path in sorted((root / "events").glob("*.jsonl")):
        raw = path.read_bytes()
        provenance[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        events.extend(json.loads(line) for line in raw.decode().splitlines())
    events.sort(key=lambda e: e["timestamp"])
    require(not any("failure" in e["type"] for e in events), "failure event recorded")
    metrics = [e["metrics"] for e in events if e["type"] == "metric"]
    train = [m for m in metrics if "train/step" in m]
    require([m["train/step"] for m in train] == list(range(steps)), "optimizer-step coverage mismatch")
    for m in train:
        require(all(math.isfinite(m[k]) for k in ("train/loss", "train/grad_norm")), "nonfinite optimizer evidence")
    require(any(m["train/grad_norm"] > 0 for m in train), "no nonzero gradients")
    checks = [e for e in events if e["type"] == "inference_engine_weight_checksum"]
    require([e["weight_version"] for e in checks] == list(range(1, steps + 2)), "checksum version coverage mismatch")
    require([e["rollout_id"] for e in checks] == [-1] + list(range(steps)), "checksum rollout coverage mismatch")
    updates = [e for e in events if e["type"] == "weight_update_result"]
    require(len(updates) == steps + 1, "update-result coverage mismatch")
    changed = []
    previous = None
    for update, event in zip(updates, checks):
        require(not update["failed_cell_ids"], "failed weight-update target")
        require(update["candidate_version"] == update["published_version"] == event["weight_version"], "published version mismatch")
        require(update["debug_weight_update_id"] == event["debug_weight_update_id"], "update identity mismatch")
        snapshots = event["engine_snapshots"]
        require(len(snapshots) == 1, "diagnostic expects one rollout engine")
        snapshot = snapshots[0]
        require(update["updated_cell_ids"] == [snapshot["cell_id"]], "engine coverage mismatch")
        require(update["snapshot_cell_id_to_hashes"][snapshot["cell_id"]] == snapshot["workers_hash"], "engine incarnation mismatch")
        tensors = snapshot["tensor_checksums"]
        require(bool(tensors), "empty tensor snapshot")
        if previous is not None:
            require(set(previous) == set(tensors), "tensor population changed")
            changed.append(sum(previous[k] != tensors[k] for k in tensors))
        previous = tensors
    require(all(n > 0 for n in changed), "no changed receiver tensors for an update")
    evaluations = [m for m in metrics if "eval/gsm8k" in m]
    require(len(evaluations) == 2, "expected baseline and final evaluation only")
    require([m["eval/step"] for m in evaluations] == [0, steps - 1], "evaluation step mismatch")
    population = receipt["data_manifest"]["splits"]["test"]["rows"]
    for m, version in zip(evaluations, (1, steps + 1)):
        require(m["eval/gsm8k/num_training_samples"] == population, "evaluation population mismatch")
        require(m["eval/gsm8k/weight_version/min"] == m["eval/gsm8k/weight_version/max"] == version, "evaluation used wrong/mixed weights")
        require(0 <= m["eval/gsm8k"] <= 1, "invalid accuracy")
    sample_report = inspect_samples(root)
    baseline_samples = sample_report["files"]["rollout_eval_0.pt"]
    final_samples = sample_report["files"][f"rollout_eval_{steps-1}.pt"]
    for metric, samples in zip(evaluations, (baseline_samples, final_samples)):
        require(math.isclose(metric["eval/gsm8k"], samples["mean_reward"], abs_tol=1e-12), "sample rewards disagree with eval metrics")
        require(math.isclose(metric["eval/gsm8k-truncated_ratio"], samples["statuses"].get("truncated", 0) / population, abs_tol=1e-12), "truncation count mismatch")
    rollout_metrics = [m for m in metrics if "rollout/raw_reward_filtered" in m]
    require(len(rollout_metrics) == steps, "rollout metric coverage mismatch")
    for i, metric in enumerate(rollout_metrics):
        require(metric["rollout/step"] == i, "rollout metric ordering mismatch")
        require(math.isclose(metric["rollout/raw_reward_filtered"], sample_report["files"][f"rollout_{i}.pt"]["mean_reward"], abs_tol=1e-12), "training sample rewards disagree with metrics")
    regraded = False
    export = root / "sample-evidence.json"
    if export.exists():
        exported = json.loads(export.read_text())
        require(exported["files"] == sample_report["files"], "sample export no longer matches original bytes")
        for field in ("prepared_test_snapshot_verified", "prepared_train_snapshot_verified", "rendered_prompt_snapshot_verified"):
            require(exported[field] == sample_report[field], "sample export snapshot mismatch: " + field)
        regraded = exported["production_rewards_regraded"] is True
    required_samples = ["rollout_eval_0.pt", "rollout_eval_" + str(steps - 1) + ".pt"]
    required_samples += ["rollout_" + str(i) + ".pt" for i in range(steps)]
    for name in required_samples:
        require((root / "samples" / name).stat().st_size > 0, "missing sample artifact: " + name)
    require(receipt["sampler_live_at_train_end"] and receipt["gpu_samples_present"], "memory sampler failed")
    with (root / "gpu.csv").open() as source:
        rows = list(csv.reader(source))
    require(len(rows) > 1 and all(len(r) == 4 for r in rows), "invalid memory sample rows")
    peaks = {}; per_gpu = {}
    for row in rows:
        device = row[1].strip()
        used = float(row[2])
        require(math.isfinite(used) and used >= 0, "invalid memory reading")
        peaks[device] = max(peaks.get(device, 0), used)
        tick = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc)
        per_gpu.setdefault(device, []).append(tick)
    expected_gpus = int(receipt["command"][receipt["command"].index("--num-gpus-per-node") + 1])
    require(len(per_gpu) == expected_gpus, "missing GPU memory population")
    started = datetime.datetime.fromisoformat(receipt["started_at"].replace("Z", "+00:00"))
    eval_events = [e for e in events if e["type"] == "metric" and "eval/gsm8k" in e["metrics"]]
    boundary = receipt["training_process_finished_at"] if "training_process_finished_at" in receipt else eval_events[-1]["timestamp"]
    ended = datetime.datetime.fromisoformat(boundary.replace("Z", "+00:00"))
    active_end = datetime.datetime.fromisoformat(eval_events[-1]["timestamp"].replace("Z", "+00:00"))
    coverage = {}
    for device, ticks in per_gpu.items():
        require(len(ticks) > 1 and ticks == sorted(ticks), "invalid per-GPU timestamp order")
        require(ticks[0] <= started + datetime.timedelta(seconds=2), "memory recording starts too late")
        require(ticks[-1] >= ended - datetime.timedelta(seconds=1), "memory recording ends before GPU work")
        gap = max((right-left).total_seconds() for left, right in zip(ticks, ticks[1:]))
        active_gaps = [(right-left).total_seconds() for left, right in zip(ticks, ticks[1:]) if left < active_end and right > started]
        active_gap = max(active_gaps)
        require(active_gap <= 1.0, "memory recording has a gap over one second during startup/train/evaluation")
        coverage[device] = {"samples": len(ticks), "span_seconds": (ticks[-1]-ticks[0]).total_seconds(),
                           "max_gap_seconds": gap, "max_gap_through_final_eval_seconds": active_gap}
    timestamps = [tick for ticks in per_gpu.values() for tick in ticks]
    first, final = [m["eval/gsm8k"] for m in evaluations]
    return {"diagnostic_plumbing_evidence_complete": True, "workshop_qualified": False,
        "learning_improved": final > first, "eval_correct_before": baseline_samples["reward_sum"],
        "eval_correct_after": final_samples["reward_sum"], "eval_population": population,
        "elapsed_seconds": receipt["elapsed_seconds"], "steps": steps,
        "per_step_seconds": [m["perf/step_time"] for m in metrics if "perf/step_time" in m],
        "training_reward_metric": "rollout/raw_reward_filtered",
        "training_reward_population": "retained saved sample rows",
        "pre_filter_training_rewards": [m["rollout/raw_reward"] for m in metrics if "rollout/raw_reward" in m],
        "retained_training_rewards": [m["rollout/raw_reward_filtered"] for m in metrics if "rollout/raw_reward_filtered" in m],
        "grad_norms": [m["train/grad_norm"] for m in train],
        "weight_versions": [e["weight_version"] for e in checks], "tensors_per_snapshot": len(previous),
        "changed_tensors_per_update": changed, "sampled_peak_memory_mib_by_gpu": peaks,
        "sample_evidence": sample_report, "production_rewards_regraded": regraded,
        "memory_coverage_by_gpu": coverage,
        "memory_coverage_boundary": "sampler covers driver exit; one-second continuity required through final evaluation; shutdown gaps reported separately",
        "memory_sample_count": len(rows), "requested_memory_sample_period_ms": 250,
        "memory_sample_window_seconds": (max(timestamps) - min(timestamps)).total_seconds(),
        "miles_commit": receipt["miles_commit"], "data_manifest": receipt["data_manifest"],
        "event_file_sha256": provenance,
        "limits": ["Sampled device memory is not an exact allocator peak.",
                   "Receiver checksums are not a full trainer-receiver tensor equality comparison.",
                   "Three full-lab repetitions per topology and offline DLI qualification remain separate."]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.run), indent=2))
