#!/usr/bin/env python3
"""Freeze deterministic task slices; keep all rollout/reward/training in Miles."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-count", type=int, default=256)
    evaluation = p.add_mutually_exclusive_group()
    evaluation.add_argument("--eval-count", type=int, default=32)
    evaluation.add_argument("--all-eval", action="store_true")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {"selection": "first N training rows; " + ("entire upstream test split" if args.all_eval else "first N test rows") + "; fixed before this run", "splits": {}}
    for split, count in (("train", args.train_count), ("test", args.eval_count)):
        source = args.assets / "dataset" / (split + ".parquet")
        rows = pq.read_table(source).to_pylist()
        if split == "test" and args.all_eval:
            count = len(rows)
        if count < 1 or len(rows) < count:
            raise ValueError("insufficient rows in " + split)
        target = args.output / (split + ".jsonl")
        records = []
        for index, row in enumerate(rows[:count]):
            messages = row["messages"]
            if not isinstance(messages, list) or not messages:
                raise ValueError("invalid message schema")
            if any(m["role"] not in ("system", "user") for m in messages):
                raise ValueError("prompt includes a completion")
            messages = [dict(m) for m in messages]
            if "\\boxed" not in "\n".join(m["content"] for m in messages):
                messages[-1]["content"] += "\nPut your final answer inside \\boxed{...}."
            records.append({"messages": messages, "label": row["label"],
                            "metadata": {"workshop_id": "gsm8k:" + split + ":" + str(index)}})
        target.write_text("".join(json.dumps(row) + "\n" for row in records))
        manifest["splits"][split] = {"rows": count, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                                     "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
