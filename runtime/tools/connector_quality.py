"""Read-only classroom-quality floor for the frozen production connector recipe."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import runtime_identity as provenance
from tools import sample_evidence
from tools.argument_checks import flag, read_json

TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
STEPS, TASKS, RESPONSES = 3, 3, 4
MIN_CORRECT = 19


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def binary_reward(value, where):
    require(number(value) and value in (0, 1), "Missing/invalid binary correctness: " + where)
    return int(value)


def observed_syntax_error(spans):
    pattern = r"\b(?:SyntaxError|IndentationError|TabError)\b|(?:bash|sh):[^\n]*(?:syntax error|unexpected EOF|unexpected end of file)"
    return any(re.search(pattern, body, re.IGNORECASE) is not None
               for span in spans if not span["sampled"]
               for body in re.findall(r"<tool_response>(.*?)</tool_response>", span["text"], re.DOTALL))


def load_cycle_checker(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    spec = importlib.util.spec_from_file_location("_workshop_quality_cycle_checker", path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(raw, str(path), "exec"), module.__dict__)
    require(callable(module.completed_tool_cycle), "Inspector lacks completed_tool_cycle")
    return module.completed_tool_cycle, hashlib.sha256(raw).hexdigest()


def anchors(root, receipt_hash, task_hash, file_hashes, identities):
    """Check available existing reports without rerunning their execution checks."""
    result = {}
    path = root / "connector-evidence.json"
    if path.exists():
        report = read_json(path)
        require(report["run_receipt_sha256"] == receipt_hash, "Diagnostic report belongs to another run receipt")
        require(report["task_manifest_sha256"] == task_hash, "Diagnostic report task manifest differs")
        for name, digest in file_hashes.items():
            require(report["files"][name]["sha256"] == digest, "Diagnostic sample hash differs: " + name)
        result[path.name] = {"sha256": sha(path), "diagnostic_checks_passed": report["diagnostic_checks_passed"]}
    path = root / "connector-regrade.json"
    if path.exists():
        report = read_json(path)
        require(report["task_manifest_sha256"] == task_hash, "Production regrade task manifest differs")
        files = report["files"]
        require(isinstance(files, list) and len({row["file"] for row in files}) == len(files), "Duplicate regrade sample file")
        files = {row["file"]: row for row in files}
        for name, digest in file_hashes.items():
            checked = files[name]
            require(checked["sha256"] == digest, "Production regrade sample hash differs: " + name)
            rows = checked["samples"]
            require(len(rows) == TASKS * RESPONSES, "Production regrade row population differs")
            observed = {}
            for row in rows:
                index = row["sample_index"]
                require(type(index) is int and index not in observed, "Invalid/duplicate regrade sample identity")
                require(type(row["task_index"]) is int, "Invalid regrade task identity")
                stored = binary_reward(row["stored_correct"], name)
                regraded = binary_reward(row["regraded_correct"], name)
                require(stored == regraded, "Stored/regraded correctness disagreement")
                observed[index] = (row["task_index"], stored)
            require(observed == identities[name], "Regrade sample/task identities differ from training rows")
        result[path.name] = {"sha256": sha(path), "all_correctness_rewards_match": report["all_correctness_rewards_match"]}
    return result


def evaluate(run_dir, tokenizer_path=None, *, inspector_path=None):
    """Return a deterministic quality report; malformed data raises, low quality does not."""
    try:
        return _evaluate(Path(run_dir).resolve(), tokenizer_path, inspector_path)
    except (KeyError, TypeError, IndexError, FileNotFoundError) as error:
        raise ValueError("Incomplete/malformed connector quality evidence: " + str(error)) from error


def _evaluate(root, tokenizer_path, inspector_path):
    receipt = read_json(root / "run.json")
    receipt_hash = sha(root / "run.json")
    require(isinstance(receipt["child_run_id"], str) and re.fullmatch(r"[0-9a-f]{32}", receipt["child_run_id"]) is not None,
            "Invalid connector run identity")
    provenance.record_identity(receipt)
    require(all(isinstance(receipt[key], str) and receipt[key] for key in ("model_profile", "task_profile")), "Missing model/task profile identity")
    sources = receipt["source_sha256"]
    require(isinstance(sources, dict) and bool(sources) and all(isinstance(k, str) and Path(k).name == k and isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for k, v in sources.items()), "Invalid source-snapshot hash metadata")
    argv = receipt["command"]
    require(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv), "Malformed connector command")
    expected = {"--num-rollout": "3", "--rollout-batch-size": "3", "--n-samples-per-prompt": "4", "--global-batch-size": "12",
                "--reward-key": "correct", "--eval-reward-key": "correct", "--train-backend": "fsdp",
                "--rollout-function-path": "verifiers_rollout.VerifiersRolloutFn"}
    for key, value in expected.items():
        require(flag(argv, key) == value, "Quality floor requires the frozen recipe: " + key)
    checkpoint = flag(argv, "--hf-checkpoint")
    require(isinstance(checkpoint, str) and Path(checkpoint).is_absolute(), "Missing canonical model-cache path")
    tokenizer_path = Path(tokenizer_path).resolve() if tokenizer_path is not None else Path(checkpoint) / "tokenizer.json"
    require(sha(tokenizer_path) == TOKENIZER_SHA256, "Unexpected tokenizer SHA256")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size()
    if inspector_path is None:
        baked = Path("/opt/workshop-env/inspect_run.py")
        inspector_path = baked if baked.is_file() else ROOT / "experiments/connector/inspect_run.py"
    inspector_path = Path(inspector_path).resolve()
    completed_tool_cycle, inspector_hash = load_cycle_checker(inspector_path)
    task_hash = sha(root / "tasks.json")
    require(task_hash == receipt["task_manifest_sha256"], "Task manifest SHA256 changed")
    tasks = read_json(root / "tasks.json")
    require(isinstance(tasks, list) and len(tasks) == TASKS, "Expected exactly three task definitions")
    task_map = {}
    names = set()
    for task in tasks:
        index = task["idx"]
        require(type(index) is int and index in range(TASKS) and index not in task_map, "Invalid/duplicate task identity")
        require(isinstance(task["name"], str) and task["name"] and task["name"] not in names, "Invalid/duplicate task name")
        require(isinstance(task["prompt"], str) and task["prompt"] and isinstance(task["expected"], str) and task["expected"], "Missing task prompt/expected output")
        task_map[index] = task; names.add(task["name"])
    expected_files = {f"rollout_{step}.pt" for step in range(STEPS)}
    found = {path.name for path in (root / "samples").glob("rollout_*.pt") if not path.name.startswith("rollout_eval_")}
    require(found == expected_files, "Training sample-file population differs from three expected steps")
    per_task = {i: {"task_index": i, "name": task_map[i]["name"], "attempts": 0, "correct": 0,
                   "completed_correct_tool_trajectories": 0, "statuses": Counter(), "stop_conditions": Counter(),
                   "empty_final_responses": 0, "episodes_with_observed_syntax_error": 0,
                   "episodes_with_error_metadata": 0, "qualifying_trajectories": []} for i in sorted(task_map)}
    per_step, file_hashes, identities, seen_indices = [], {}, {}, set()
    for step in range(STEPS):
        name = f"rollout_{step}.pt"; path = root / "samples" / name
        payload = sample_evidence.read_samples(path)
        require(type(payload["rollout_id"]) is int and payload["rollout_id"] == step, "Sample envelope step identity mismatch")
        rows = payload["samples"]
        require(len(rows) == TASKS * RESPONSES, "Missing/extra training row in " + name)
        file_hashes[name] = sha(path); identities[name] = {}
        task_counts, groups = Counter(), defaultdict(list)
        correct_count = cycles = 0
        for sample in rows:
            index, group = sample["index"], sample["group_index"]
            require(type(index) is int and index >= 0 and index not in seen_indices, "Invalid/duplicate training sample identity")
            require(type(group) is int and group >= 0, "Invalid training group identity")
            seen_indices.add(index)
            meta = sample["metadata"]["verifiers"]
            task_id = meta["task_index"]
            require(type(task_id) is int and task_id in task_map, "Invalid sample task identity")
            require(type(meta["branch_index"]) is int and meta["branch_index"] == 0, "Frozen recipe expects one branch per sample")
            require(sample["prompt"] == task_map[task_id]["prompt"], "Sample prompt differs from captured task")
            correct = binary_reward(sample["reward"]["correct"], name)
            require(binary_reward(meta["rewards"]["correct"], name) == correct and binary_reward(meta["metrics"]["passed"], name) == correct,
                    "Stored correctness disagrees with production metric/reward fields")
            status = sample["status"]
            require(status in ("completed", "truncated", "failed", "aborted"), "Invalid/unfinalized sample status")
            require(isinstance(meta["stop_condition"], str) and meta["stop_condition"], "Missing stop condition")
            require(isinstance(sample["response"], str), "Invalid final response")
            tokens, length = sample["tokens"], sample["response_length"]
            require(isinstance(tokens, list) and all(type(t) is int and 0 <= t < vocab_size for t in tokens), "Invalid token IDs")
            require(type(length) is int and 0 <= length <= len(tokens), "Invalid response length")
            mask, probs = sample["loss_mask"], sample["rollout_log_probs"]
            require(isinstance(mask, list) and isinstance(probs, list) and len(mask) == len(probs) == length, "Token/mask/logprob length mismatch")
            require(all(type(m) is int and m in (0, 1) for m in mask) and (length == 0 or any(mask)), "Invalid loss mask")
            require(all(number(p) for p in probs) and all(p == 0 for p, m in zip(probs, mask) if m == 0), "Invalid rollout logprobs/context mapping")
            start = len(tokens) - length
            require(task_map[task_id]["prompt"] in tokenizer.decode(tokens[:start], skip_special_tokens=False), "Task prompt missing from initial token prefix")
            suffix, spans = tokens[start:], []
            for sampled, offsets in itertools.groupby(range(length), key=lambda i: mask[i]):
                offsets = list(offsets); left, right = offsets[0], offsets[-1] + 1
                spans.append({"sampled": bool(sampled), "start": left, "end": right,
                              "text": tokenizer.decode(suffix[left:right], skip_special_tokens=False)})
            accepted = completed_tool_cycle(sample, spans)
            syntax_error = observed_syntax_error(spans)
            entry = per_task[task_id]
            entry["attempts"] += 1; entry["correct"] += correct
            entry["completed_correct_tool_trajectories"] += int(accepted)
            entry["statuses"][status] += 1; entry["stop_conditions"][meta["stop_condition"]] += 1
            entry["empty_final_responses"] += int(not sample["response"].strip())
            entry["episodes_with_observed_syntax_error"] += int(syntax_error)
            entry["episodes_with_error_metadata"] += int(bool(meta.get("error")))
            if accepted: entry["qualifying_trajectories"].append({"file": name, "sample_index": index, "group_index": group})
            correct_count += correct; cycles += int(accepted)
            task_counts[task_id] += 1; groups[group].append(task_id); identities[name][index] = (task_id, correct)
        require(task_counts == Counter({i: RESPONSES for i in task_map}), "Per-task training population differs in " + name)
        require(len(groups) == TASKS and all(len(ids) == RESPONSES and len(set(ids)) == 1 for ids in groups.values()), "Training group mixes or omits tasks")
        per_step.append({"step": step, "attempts": len(rows), "correct": correct_count, "completed_correct_tool_trajectories": cycles})
    checked_anchors = anchors(root, receipt_hash, task_hash, file_hashes, identities)
    total_correct = sum(entry["correct"] for entry in per_task.values())
    failures = []
    if total_correct < MIN_CORRECT: failures.append(f"Only {total_correct}/36 training responses correct; require at least {MIN_CORRECT}/36")
    for entry in per_task.values():
        entry["statuses"] = dict(sorted(entry["statuses"].items()))
        entry["stop_conditions"] = dict(sorted(entry["stop_conditions"].items()))
        entry["task_floor_met"] = entry["completed_correct_tool_trajectories"] >= 1
        entry["preferred_two_met"] = entry["completed_correct_tool_trajectories"] >= 2
        entry["failures"] = [] if entry["task_floor_met"] else ["No completed correct tool-assisted training trajectory"]
        if entry["failures"]: failures.append(f'Task {entry["task_index"]} ({entry["name"]}): ' + entry["failures"][0])
    return {"schema_version": 1, "classroom_ready": not failures,
            "status": "ready_by_quality_floor" if not failures else "classroom_not_ready", "failures": failures,
            "criteria": {"steps": STEPS, "tasks": TASKS, "responses_per_task_per_step": RESPONSES,
                         "expected_attempts": 36, "minimum_correct": MIN_CORRECT, "minimum_tool_trajectories_per_task": 1,
                         "preferred_tool_trajectories_per_task": 2, "positive_eval_delta_required": False},
            "totals": {"attempts": 36, "correct": total_correct,
                       "completed_correct_tool_trajectories": sum(e["completed_correct_tool_trajectories"] for e in per_task.values()),
                       "empty_final_responses": sum(e["empty_final_responses"] for e in per_task.values()),
                       "episodes_with_observed_syntax_error": sum(e["episodes_with_observed_syntax_error"] for e in per_task.values())},
            "per_task": list(per_task.values()), "per_step": per_step,
            "run_receipt_sha256": receipt_hash, "task_manifest_sha256": task_hash, "sample_file_sha256": file_hashes,
            "evaluator_sha256": sha(__file__), "reader_sha256": sha(__file__), "sample_reader_sha256": sha(sample_evidence.__file__),
            "tool_cycle_source": {"path": str(inspector_path), "sha256": inspector_hash, "function": "completed_tool_cycle"},
            "tokenizer": {"path": str(tokenizer_path), "sha256": TOKENIZER_SHA256, "package_version": importlib.metadata.version("tokenizers")},
            "source_parameters": {**provenance.copied_fields(receipt), "command": argv, "child_run_id": receipt["child_run_id"], "image_id": receipt["image_id"],
                                  "model_profile": receipt["model_profile"], "task_profile": receipt["task_profile"],
                                  "source_sha256": receipt["source_sha256"]},
            "checked_report_anchors": checked_anchors,
            "scope": "Classroom quality floor only; existing execution, cleanup, provenance and production regrade checks remain separate requirements",
            "limits": ["Every training row is counted; evaluation rows are outside this quality denominator.",
                       "Tool counts are trajectories containing an accepted cycle, not the total number of calls.",
                       "Syntax observations match Python syntax exception names or shell syntax/EOF messages in excluded tool responses; they are not an exhaustive error classifier. Raw JSON alone is not classified as a parser failure.",
                       "This evaluator does not execute generated code or rerun the scorer; available existing report hashes/identities are cross-checked.",
                       "The classroom floor is not a statistical guarantee or held-out learning claim."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--inspector", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-classroom-quality", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate(args.run, args.tokenizer, inspector_path=args.inspector)
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        target = args.output.resolve()
        require(target not in {args.run.resolve() / "run.json", args.run.resolve() / "tasks.json",
                               args.run.resolve() / "connector-evidence.json", args.run.resolve() / "connector-regrade.json",
                               Path(report["tokenizer"]["path"]).resolve()}, "Quality output would overwrite an input")
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(rendered); temporary.replace(target)
    print(rendered, end="")
    return 2 if args.require_classroom_quality and not report["classroom_ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
