"""Re-run the released task grader inside the isolated offline candidate image."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, "/dli/task")
from tools.sample_evidence import read_samples
from code_golf_v1.taskset import CodeGolfData, CodeGolfTask
from verifiers.v1.runtimes.subprocess import SubprocessConfig, SubprocessRuntime


async def regrade(root):
    assert os.environ.get("WORKSHOP_DEDICATED_CONTAINER") == "1"
    receipt = json.loads((root / "run.json").read_text())
    raw = (root / "tasks.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt["task_manifest_sha256"]
    tasks = {row["idx"]: CodeGolfTask(CodeGolfData(**row)) for row in json.loads(raw)}
    results = []
    for path in sorted((root / "samples").glob("*.pt")):
        rows = []
        for sample in read_samples(path)["samples"]:
            task = tasks[sample["metadata"]["verifiers"]["task_index"]]
            trace = SimpleNamespace(last_reply=sample["response"], metrics={})
            runtime = SubprocessRuntime(SubprocessConfig())
            await runtime.start()
            try:
                trace.metrics = await asyncio.wait_for(task.evaluate(trace, runtime), timeout=10)
                observed = await task.correct(trace)
            finally:
                await runtime.stop()
            expected = sample["reward"]["correct"]
            rows.append({"sample_index": sample["index"], "task_index": task.data.idx,
                         "stored_correct": expected, "regraded_correct": observed})
            assert expected == observed, (path.name, sample["index"], expected, observed)
        results.append({"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "samples": rows})
    return {"all_correctness_rewards_match": True, "files": results,
            "task_manifest_sha256": receipt["task_manifest_sha256"],
            "grader_source_sha256": hashlib.sha256(Path(sys.modules[CodeGolfTask.__module__].__file__).read_bytes()).hexdigest(),
            "reader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope": "Correctness re-executed on fresh subprocess runtimes; timing/brevity bonuses are not revalidated"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(regrade(args.run))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_correctness_rewards_match": True, "sample_files": len(result["files"])}))
