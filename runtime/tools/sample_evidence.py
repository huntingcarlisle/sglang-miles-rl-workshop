"""Validate the released dense, single-turn Miles debug sample format.

Plain-data unpickling rejects class loading and tensor storage references. This
reader intentionally rejects unsupported schemas instead of executing pickle code.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import zipfile


class PlainData(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Class loading is forbidden in diagnostic samples")

    def persistent_load(self, identifier):
        raise ValueError("Tensor storage is unsupported by this dense-sample reader")


def read_samples(path):
    with zipfile.ZipFile(path) as archive:
        entries = [item for item in archive.infolist() if item.filename.endswith("/data.pkl")]
        if len(entries) != 1 or entries[0].file_size > 64 * 1024 * 1024:
            raise ValueError("Unexpected sample archive")
        data = PlainData(io.BytesIO(archive.read(entries[0]))).load()
    if not isinstance(data, dict) or not isinstance(data["samples"], list):
        raise ValueError("Invalid sample envelope")
    return data


def inspect_samples(root, regrade=False):
    receipt = json.loads((root / "run.json").read_text())
    argv = receipt["command"]
    value = lambda flag: int(argv[argv.index(flag) + 1])
    steps, groups, per_group = value("--num-rollout"), value("--rollout-batch-size"), value("--n-samples-per-prompt")
    population = receipt["data_manifest"]["splits"]["test"]["rows"]
    scorer = None
    if regrade:
        from miles.rollout.rm_hub.math_utils import grade_answer_verl
        scorer = grade_answer_verl
        assert scorer(r"\boxed{2}", "2") and not scorer(r"\boxed{3}", "2") and not scorer("2", "2")
    frozen = {}
    for split in ("train", "test"):
        prepared = root / "data" / (split + ".jsonl")
        if prepared.exists():
            raw = prepared.read_bytes()
            expected = receipt["data_manifest"]["splits"][split]
            if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
                raise ValueError("Prepared snapshot hash mismatch: " + split)
            rows = list(map(json.loads, raw.decode().splitlines()))
            frozen[split] = {row["metadata"]["workshop_id"]: row for row in rows}
            if len(rows) != expected["rows"] or len(frozen[split]) != len(rows):
                raise ValueError("Prepared snapshot population mismatch: " + split)
    if "rendered_prompts_sha256" in receipt and (set(frozen) != {"train", "test"} or not (root / "data/rendered-prompts.json").is_file()):
        raise ValueError("Declared frozen task/prompt snapshots are missing")
    rendered = None
    rendered_path = root / "data/rendered-prompts.json"
    if rendered_path.exists():
        raw = rendered_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt["rendered_prompts_sha256"]:
            raise ValueError("Rendered prompt snapshot hash mismatch")
        rendered = json.loads(raw)
        for split in ("train", "test"):
            if set(rendered[split]) != set(frozen[split]):
                raise ValueError("Rendered task population differs from prepared snapshot")
            if any(rendered[split][key]["label"] != row["label"] for key, row in frozen[split].items()):
                raise ValueError("Rendered labels differ from prepared snapshot")
    expectations = [("rollout_eval_0.pt", 0, 1, population, True),
                    (f"rollout_eval_{steps-1}.pt", steps-1, steps+1, population, True)]
    expectations += [(f"rollout_{i}.pt", i, i+1, groups*per_group, False) for i in range(steps)]
    reports = {}; evaluations = []
    for filename, rollout, version, count, is_eval in expectations:
        path = root / "samples" / filename
        payload = read_samples(path)
        if payload["rollout_id"] != rollout or len(payload["samples"]) != count:
            raise ValueError("Sample population mismatch: " + filename)
        identities = {}; rewards = []; statuses = Counter(); grouped = {}
        for sample in payload["samples"]:
            identity = sample["metadata"]["workshop_id"]
            split = "test" if is_eval else "train"
            if split in frozen and (identity not in frozen[split] or sample["label"] != frozen[split][identity]["label"]):
                raise ValueError("Unknown task identity or changed label")
            if rendered is not None and sample["prompt"] != rendered[split][identity]["prompt"]:
                raise ValueError("Sample prompt differs from exact frozen chat template")
            if sample["status"] not in ("completed", "truncated") or sample["reward"] not in (0, 1):
                raise ValueError("Invalid sample status/reward: " + filename)
            length = sample["response_length"]
            if length < 0 or length > len(sample["tokens"]) or len(sample["rollout_log_probs"]) != length:
                raise ValueError("Invalid token/logprob lengths")
            if not all(math.isfinite(x) for x in sample["rollout_log_probs"]):
                raise ValueError("Nonfinite rollout logprob")
            if sample["loss_mask"] is not None and len(sample["loss_mask"]) != length:
                raise ValueError("Invalid loss mask")
            spans = [span for call in sample["weight_versions"] for span in call["spans"]]
            if not spans or any(int(span["version"]) != version for span in spans):
                raise ValueError("Sample used wrong/mixed output weights")
            if len(sample["weight_versions"]) != 1:
                raise ValueError("Core recipe requires one generation call")
            expected_start = len(sample["tokens"]) - length
            if sample["weight_versions"][0]["output_start"] != expected_start:
                raise ValueError("Weight span does not begin at response boundary")
            for span in spans:
                if span["abs_start"] != expected_start or not span["abs_start"] < span["abs_end"] <= len(sample["tokens"]):
                    raise ValueError("Invalid or noncontiguous output span bounds")
                expected_start = span["abs_end"]
            if expected_start != len(sample["tokens"]):
                raise ValueError("Weight spans do not cover the complete response")
            if scorer is not None and int(scorer(sample["response"], sample["label"])) != sample["reward"]:
                raise ValueError("Stored reward disagrees with production grader")
            rewards.append(sample["reward"]); statuses[sample["status"]] += 1
            key = json.dumps([sample["prompt"], sample["label"]], sort_keys=True)
            if is_eval:
                if identity in identities:
                    raise ValueError("Duplicate held-out task")
                identities[identity] = key
            else:
                grouped.setdefault(sample["group_index"], []).append(identity)
        if is_eval:
            expected_ids = {f"gsm8k:test:{i}" for i in range(population)}
            if set(identities) != expected_ids:
                raise ValueError("Held-out task ID set differs from fixed population")
            evaluations.append((identities, payload["samples"]))
        elif len(grouped) != groups or any(len(ids) != per_group or len(set(ids)) != 1 for ids in grouped.values()):
            raise ValueError("Training group structure mismatch")
        reports[filename] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "samples": count,
            "reward_sum": sum(rewards), "mean_reward": sum(rewards)/count, "statuses": dict(statuses),
            "expected_output_version": version}
    if evaluations[0][0] != evaluations[1][0]:
        raise ValueError("Baseline/final prompt-label mappings differ")
    return {"schema_version": 1, "files": reports, "production_rewards_regraded": regrade,
            "prepared_test_snapshot_verified": "test" in frozen,
            "prepared_train_snapshot_verified": "train" in frozen,
            "rendered_prompt_snapshot_verified": rendered is not None}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--regrade", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = inspect_samples(args.run, args.regrade)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"sample_files_verified": len(report["files"]),
                      "production_rewards_regraded": report["production_rewards_regraded"]}))
