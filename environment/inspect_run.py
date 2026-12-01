"""Inspect saved Miles/Verifiers evidence without executing model-produced code."""
import argparse
from collections import Counter, defaultdict
import csv
import datetime as dt
import hashlib
import importlib.metadata
import itertools
import json
import math
import re
from pathlib import Path
import sys

repo = Path("/dli/task")
if not (repo / "tools/sample_evidence.py").is_file():
    repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
from tools import runtime_identity as provenance
from tools.sample_evidence import read_samples
from tokenizers import Tokenizer

TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def require(value, message):
    if not value:
        raise ValueError(message)


def completed_tool_cycle(sample, spans):
    if sample["status"] != "completed" or sample["reward"]["correct"] != 1:
        return False
    for left, middle, right in zip(spans, spans[1:], spans[2:]):
        if not (left["sampled"] and not middle["sampled"] and right["sampled"] and right["text"].strip()):
            continue
        if "<tool_response>" not in middle["text"]:
            continue
        for body in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", left["text"], re.DOTALL):
            try:
                call = json.loads(body)
            except json.JSONDecodeError:
                continue
            if isinstance(call, dict) and call.get("name") == "bash" and isinstance(call.get("arguments"), dict):
                command = call["arguments"].get("command")
                if isinstance(command, str) and command.strip():
                    return True
    return False


def inspect(root, tokenizer_path, require_tools=False):
    receipt = json.loads((root / "run.json").read_text())
    require(receipt["exit_code"] == 0 and not receipt["cleanup_errors"] and "error" not in receipt, "Run or cleanup failed")
    if "source_sha256" in receipt:
        require(bool(receipt["source_sha256"]), "Empty source snapshot")
        for name, digest in receipt["source_sha256"].items():
            require(Path(name).name == name, "Source snapshot must use basenames")
            require(hashlib.sha256((root / "source" / name).read_bytes()).hexdigest() == digest, "Source snapshot changed: " + name)
    argv = receipt["command"]
    arg = lambda flag: argv[argv.index(flag) + 1]
    steps, groups, width = (int(arg(f)) for f in ("--num-rollout", "--rollout-batch-size", "--n-samples-per-prompt"))
    require(arg("--reward-key") == arg("--eval-reward-key") == "correct", "Wrong reward selection")
    raw_tasks = (root / "tasks.json").read_bytes()
    require(hashlib.sha256(raw_tasks).hexdigest() == receipt["task_manifest_sha256"], "Task manifest hash changed")
    tasks = json.loads(raw_tasks)
    require(len(tasks) == groups and len({t["idx"] for t in tasks}) == groups, "Task population mismatch")
    tasks = {t["idx"]: t for t in tasks}
    require(hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == TOKENIZER_SHA, "Unexpected tokenizer bytes")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    events = []
    hashes = {}
    for path in sorted((root / "events").glob("*.jsonl")):
        raw = path.read_bytes()
        hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        events.extend(json.loads(line) for line in raw.decode().splitlines())
    events.sort(key=lambda e: e["timestamp"])
    require(events and not any("failure" in e["type"] for e in events), "Missing events or recorded failure")
    metrics = [e["metrics"] for e in events if e["type"] == "metric"]
    train = [m for m in metrics if "train/step" in m]
    require([m["train/step"] for m in train] == list(range(steps)), "Optimizer-step coverage mismatch")
    require(all(math.isfinite(m[k]) for m in train for k in ("train/loss", "train/grad_norm")), "Nonfinite optimizer evidence")
    require(any(m["train/grad_norm"] > 0 for m in train), "No nonzero gradient")
    updates = [e for e in events if e["type"] == "weight_update_result"]
    checks = [e for e in events if e["type"] == "inference_engine_weight_checksum"]
    require(len(updates) == len(checks) == steps + 1, "Weight event population mismatch")
    require([e["weight_version"] for e in checks] == list(range(1, steps + 2)), "Receiver version coverage mismatch")
    changed, previous = [], None
    for update, check in zip(updates, checks):
        require(not update["failed_cell_ids"], "Failed weight receiver")
        require(update["candidate_version"] == update["published_version"] == check["weight_version"], "Published version mismatch")
        require(update["debug_weight_update_id"] == check["debug_weight_update_id"], "Weight update identity mismatch")
        require(len(check["engine_snapshots"]) == 1, "Expected one rollout engine")
        snapshot = check["engine_snapshots"][0]
        require(update["updated_cell_ids"] == [snapshot["cell_id"]], "Receiver coverage mismatch")
        require(update["snapshot_cell_id_to_hashes"][snapshot["cell_id"]] == snapshot["workers_hash"], "Receiver incarnation mismatch")
        tensors = snapshot["tensor_checksums"]
        require(tensors, "Empty receiver checksum population")
        if previous is not None:
            require(set(previous) == set(tensors), "Receiver tensor population changed")
            changed.append(sum(previous[k] != tensors[k] for k in tensors))
        previous = tensors
    require(any(changed), "No changed receiver tensors")
    expected_files = {f"rollout_{i}.pt": (i, width, False) for i in range(steps)}
    expected_files.update({f"rollout_eval_{i}.pt": (i, int(arg("--n-samples-per-eval-prompt")), True) for i in (0, steps - 1)})
    require({p.name for p in (root / "samples").glob("*.pt")} == set(expected_files), "Sample file population changed")
    reports, examples = {}, []
    for filename, (rollout, per_task, is_eval) in expected_files.items():
        path = root / "samples" / filename
        payload = read_samples(path)
        require(payload["rollout_id"] == rollout and len(payload["samples"]) == groups * per_task, "Sample population mismatch: " + filename)
        counts, statuses, stops = Counter(), Counter(), Counter()
        grouped = defaultdict(list)
        rewards, policy_tokens, excluded_tokens, tool_pairs, versioned, accepted_cycles = [], 0, 0, 0, 0, 0
        for sample in payload["samples"]:
            meta = sample["metadata"]["verifiers"]
            require(not meta.get("error"), "Explicit Verifiers error metadata")
            task = tasks[meta["task_index"]]
            require(sample["prompt"] == task["prompt"], "Sample prompt differs from captured task")
            reward = sample["reward"]["correct"]
            require(reward in (0.0, 1.0) and meta["rewards"]["correct"] == reward, "Correctness reward mismatch")
            require(meta["metrics"]["passed"] == reward, "Stored grader metric disagrees with selected reward")
            require(sample["status"] in ("completed", "truncated"), "Unexpected error sample")
            length = sample["response_length"]
            mask, probs = sample["loss_mask"], sample["rollout_log_probs"]
            require(0 < length <= len(sample["tokens"]) and len(mask) == len(probs) == length, "Token/mask/logprob length mismatch")
            require(all(x in (0, 1) for x in mask) and any(mask), "Invalid or empty policy mask")
            require(all(math.isfinite(x) for x in probs), "Nonfinite rollout logprob")
            require(all(prob == 0 for prob, keep in zip(probs, mask) if keep == 0), "Nonzero rollout logprob on excluded context")
            response = sample["tokens"][-length:]
            spans = []
            for sampled, indices in itertools.groupby(range(length), key=lambda i: mask[i]):
                ids = list(indices)
                spans.append({"sampled": bool(sampled), "start": ids[0], "end": ids[-1] + 1,
                              "text": tokenizer.decode(response[ids[0]:ids[-1]+1], skip_special_tokens=False)})
            pair = any(left["sampled"] and "<tool_call>" in left["text"] and not right["sampled"] and "<tool_response>" in right["text"] for left, right in zip(spans, spans[1:]))
            tool_pairs += int(pair)
            accepted_cycles += int(completed_tool_cycle(sample, spans))
            if pair and len(examples) < 3:
                examples.append({"file": filename, "sample_index": sample["index"], "task": task["name"], "correct": reward, "spans": spans})
            counts[task["idx"]] += 1
            grouped[sample["group_index"]].append(task["idx"])
            statuses[sample["status"]] += 1
            stops[meta["stop_condition"]] += 1
            rewards.append(reward)
            policy_tokens += sum(mask)
            excluded_tokens += length - sum(mask)
            versioned += int(bool(sample["weight_versions"]))
        require(counts == Counter({i: per_task for i in tasks}), "Task coverage mismatch")
        require(len(grouped) == groups and all(len(v) == per_task and len(set(v)) == 1 for v in grouped.values()), "Reward group mixes tasks")
        mean = sum(rewards) / len(rewards)
        matching = [m for m in metrics if m.get("eval/step") == rollout] if is_eval else [m for m in metrics if m.get("rollout/step") == rollout and "rollout/raw_reward_filtered" in m]
        require(len(matching) == 1, "Missing or duplicate score metric")
        metric = matching[0]
        if is_eval:
            score_keys = [k.removesuffix("/num_training_samples") for k in metric if k.startswith("eval/") and k.endswith("/num_training_samples")]
            require(len(score_keys) == 1, "Ambiguous eval score")
            score_key = score_keys[0]
            require(metric[score_key + "/num_training_samples"] == len(rewards), "Eval metric population mismatch")
        else:
            score_key = "rollout/raw_reward_filtered"
        require(math.isclose(metric[score_key], mean, abs_tol=1e-12), "Metric disagrees with stored correctness")
        reports[filename] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "samples": len(rewards), "correct": sum(rewards), "mean_correct": mean,
            "task_counts": dict(counts), "statuses": dict(statuses), "stop_conditions": dict(stops), "policy_tokens": policy_tokens,
            "excluded_context_tokens": excluded_tokens, "samples_with_tool_call_and_response": tool_pairs, "samples_with_policy_version_metadata": versioned, "completed_correct_tool_cycles": accepted_cycles}
    if require_tools:
        require(sum(v["completed_correct_tool_cycles"] for k,v in reports.items() if not k.startswith("rollout_eval")) > 0, "No completed correct tool-assisted training episode")
    rows = list(csv.reader((root / "gpu.csv").open()))
    devices = defaultdict(list)
    for row in rows:
        require(len(row) == 4, "Invalid GPU sample row")
        tick = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc)
        memory = float(row[2])
        require(math.isfinite(memory) and memory >= 0, "Invalid memory reading")
        devices[row[1].strip()].append((tick, memory))
    require(len(devices) == int(arg("--num-gpus-per-node")), "Missing GPU memory population")
    start = dt.datetime.fromisoformat(receipt["started_at"])
    end = dt.datetime.fromisoformat(receipt["training_process_finished_at"])
    final_eval = max(dt.datetime.fromisoformat(e["timestamp"].replace("Z", "+00:00")) for e in events if e["type"] == "metric" and "eval/step" in e["metrics"])
    coverage = {}
    for device, readings in devices.items():
        times = [t for t, m in readings]
        require(len(times) > 1 and times == sorted(times), "Invalid memory timeline")
        require(times[0] <= start + dt.timedelta(seconds=2) and times[-1] >= end - dt.timedelta(seconds=1), "Memory timeline misses run boundary")
        gap = max((b-a).total_seconds() for a,b in zip(times,times[1:]))
        coverage[device] = {"samples": len(times), "max_gap_seconds": gap, "max_gap_through_final_eval_seconds": max((b-a).total_seconds() for a,b in zip(times,times[1:]) if a < final_eval and b > start), "sampled_peak_mib": max(m for t,m in readings)}
    return {"run": root.name, "diagnostic_checks_passed": True, "workshop_qualified": False, "elapsed_seconds": receipt["elapsed_seconds"],
        "tools_profile_acceptance_required": require_tools, "source_snapshot_verified": "source_sha256" in receipt,
        "model_profile": receipt.get("model_profile", "core"), **provenance.copied_fields(receipt), "image_id": receipt["image_id"], "steps": steps,
        "grad_norms": [m["train/grad_norm"] for m in train], "per_step_seconds": [m["perf/step_time"] for m in metrics if "perf/step_time" in m],
        "receiver_versions": [e["weight_version"] for e in checks], "receiver_tensors_per_snapshot": len(previous), "changed_receiver_tensors_per_update": changed,
        "files": reports, "tool_trace_examples": examples, "gpu_memory": coverage, "event_sha256": hashes, "task_manifest_sha256": receipt["task_manifest_sha256"],
        "run_receipt_sha256": hashlib.sha256((root / "run.json").read_bytes()).hexdigest(), "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tokenizer_sha256": TOKENIZER_SHA, "tokenizers_version": importlib.metadata.version("tokenizers"),
        "limits": ["Same three tasks in train and evaluation; not held-out generalization or statistically established improvement.",
            "Sample policy-version fields are counted, not inferred from receiver versions. Empty fields mean per-sample staleness is unknown.",
            "Stored grader metrics cross-checked; generated programs were not independently re-executed by this CPU inspector.",
            "Receiver checksum changes are not a full trainer-receiver tensor equality comparison.",
            "Response length includes tool/context tokens; only loss-mask ones are policy tokens.",
            "Memory is sampled device usage, not an exact allocator peak. Source bytes are checked when snapshots exist; host-side image/mount receipts and complete-notebook qualification are separate."]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require-tools", action="store_true")
    args = p.parse_args()
    result = inspect(args.run, args.tokenizer, args.require_tools)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("run", "diagnostic_checks_passed", "elapsed_seconds", "grad_norms", "changed_receiver_tensors_per_update", "gpu_memory")}))
