"""Notebook presentation and process orchestration; RL stays in released Miles."""
import datetime
import html
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

from tools import runtime_identity as provenance
from tools.summarize_run import summarize
from tools.process_cleanup import recover_launcher
from tools.sample_evidence import read_samples

ROOT = Path(__file__).resolve().parents[1]


def preflight(owner_run_id=None):
    environment = dict(os.environ)
    if owner_run_id is not None:
        if not isinstance(owner_run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", owner_run_id):
            raise ValueError("Invalid preflight ownership identity")
        environment["WORKSHOP_CHILD_RUN_ID"] = owner_run_id
    environment.pop("JUPYTER_TOKEN", None)
    subprocess.run([sys.executable, str(ROOT / "tools/preflight.py")], check=True, env=environment)
    subprocess.run([sys.executable, str(ROOT / "tools/assets.py"), "verify", "--root", str(ROOT / ".cache/assets")], check=True, env=environment)
    data = json.loads((ROOT / ".cache/data-final/manifest.json").read_text())
    gpus = int(os.environ.get("WORKSHOP_GPUS", "1"))
    if gpus not in (1, 2):
        raise ValueError("This lab supports one or two GPUs per seat")
    print("Seat GPUs:", gpus)
    print("Training examples:", data["splits"]["train"]["rows"])
    print("Held-out examples:", data["splits"]["test"]["rows"])
    return {"gpus": gpus, "data": data}


def grader_controls():
    from miles.rollout.rm_hub.math_utils import grade_answer_verl
    responses = [r"The answer is \boxed{2}.", r"The answer is \boxed{3}.", "The answer is 2."]
    return responses, [int(grade_answer_verl(response, "2")) for response in responses]


def progress(run):
    values = {"updates": 0, "baseline": None, "final": None, "version": None}
    for path in sorted((run / "events").glob("*.jsonl")):
        raw = path.read_bytes()
        complete = raw[:raw.rfind(b"\n") + 1]
        for line in complete.splitlines():
            event = json.loads(line)
            if event["type"] == "inference_engine_weight_checksum":
                values["version"] = max(values["version"] or 0, event["weight_version"])
            if event["type"] != "metric":
                continue
            metrics = event["metrics"]
            if "train/step" in metrics:
                values["updates"] = max(values["updates"], int(metrics["train/step"]) + 1)
            if "eval/gsm8k" in metrics:
                key = "baseline" if metrics["eval/step"] == 0 else "final"
                values[key] = metrics["eval/gsm8k"]
    return values


def run_training(*, gpus, prompts, samples, global_batch, steps=60, model_profile="core", learning_rate=1e-6,
                 progress_callback=None, plan_callback=None):
    """Run the rehearsed recipe; optional callbacks receive JSON-compatible dicts.

    A plan is emitted before Popen (without creating the run directory). Its
    timeout and schedule describe the unchanged launcher defaults. Supplying a
    progress callback replaces IPython display entirely. Callback errors propagate;
    after launch they use the same owned-process recovery path as interruption.
    """
    for callback in (progress_callback, plan_callback):
        if callback is not None and not callable(callback):
            raise TypeError("Callbacks must be callable or None")
    if progress_callback is None:
        from IPython.display import HTML, display
    expected_steps = {"core": 60, "larger": 3}.get(model_profile)
    if (prompts, samples, global_batch, steps) != (8, 4, 32, expected_steps):
        raise ValueError("Use the rehearsed core or larger-model recipe")
    name = os.environ.get("WORKSHOP_RUN_ID") or ("lab-" + uuid.uuid4().hex[:12])
    if model_profile != "core":
        name += "-" + model_profile
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Invalid run ID")
    output = ROOT / "artifacts" / name
    output.parent.mkdir(exist_ok=True)
    log_path = output.parent / (name + "-launcher.log")
    argv = [sys.executable, str(ROOT / "tools/launch.py"), "--gpus", str(gpus), "--steps", str(steps),
            "--learning-rate", str(learning_rate), "--prompts", str(prompts), "--samples", str(samples), "--model-profile", model_profile,
            "--assets", str(ROOT / ".cache/assets"), "--data", str(ROOT / ".cache/data-final"),
            "--output", str(output)]
    started = time.monotonic()
    panel = None
    if progress_callback is None:
        panel = display(HTML("Starting the released Miles job. Logs will remain in artifacts/."), display_id=True)

    def report(stage, state):
        progress_callback({"child_run_id": child_run_id, "stage": stage, "progress": dict(state),
                           "elapsed_seconds": time.monotonic() - started, "output": str(output)})

    with log_path.open("x") as log:
        child_run_id = uuid.uuid4().hex
        child_env = dict(os.environ, WORKSHOP_CHILD_RUN_ID=child_run_id, WORKSHOP_RUNTIME_IDENTITY=json.dumps(provenance.current_identity()))
        child_env.pop("JUPYTER_TOKEN", None)
        if plan_callback is not None:
            plan_callback({"child_run_id": child_run_id, "command": list(argv), "output": str(output),
                           "timeout_seconds": 1800, "model_profile": model_profile, "schedule": "baseline",
                           "gpus": gpus, "steps": steps})
        process = None
        try:
            process = subprocess.Popen(argv, cwd=ROOT, env=child_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            if progress_callback is not None:
                report("starting", progress(output))
            while process.poll() is None:
                state = progress(output)
                if progress_callback is not None:
                    report("training", state)
                else:
                    baseline = "pending" if state["baseline"] is None else f'{state["baseline"]:.1%}'
                    panel.update(HTML(
                        f'<p><b>Updates completed:</b> {state["updates"]}/{steps} '
                        f'&nbsp; <b>Elapsed:</b> {(time.monotonic()-started)/60:.1f} min<br>'
                        f'<b>Baseline:</b> {baseline} &nbsp; <b>Rollout weight version:</b> {state["version"]}<br>'
                        f'Raw logs: <code>artifacts/{html.escape(name)}/train.log</code></p>'))
                time.sleep(2)
        except BaseException:
            if process is not None:
                if process.poll() is None:
                    process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    pass
            recover_launcher(process, child_run_id, output, ROOT / ".cache/needs-cleanup")
            raise
    if process.returncode:
        recover_launcher(process, child_run_id, output, ROOT / ".cache/needs-cleanup")
        raise RuntimeError(f"Run exited {process.returncode}. Inspect {log_path} and {output}/train.log; cleanup evidence is in interruption.json.")
    def finished_report(stage):
        if progress_callback is not None:
            try:
                report(stage, progress(output))
            except BaseException:
                recover_launcher(process, child_run_id, output, ROOT / ".cache/needs-cleanup")
                raise

    finished_report("verifying")
    subprocess.run([sys.executable, str(ROOT / "tools/sample_evidence.py"), str(output), "--regrade", "--output", str(output / "sample-evidence.json")], check=True, env=child_env)
    result = summarize(output)
    result["notebook_call_seconds"] = time.monotonic() - started
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if progress_callback is None:
        panel.update(HTML(f'<p><b>Run complete.</b> Evidence checked and saved in <code>artifacts/{html.escape(name)}</code>.</p>'))
    else:
        finished_report("complete")
    print("Before:", result["eval_correct_before"], "/", result["eval_population"])
    print("After: ", result["eval_correct_after"], "/", result["eval_population"])
    print("Observed improvement:", result["learning_improved"])
    return result, output


def plot_result(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.display import Image, display
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    rewards = result["retained_training_rewards"]
    axes[0].plot(range(1, len(rewards) + 1), rewards, color="#386cb0", linewidth=1)
    axes[0].set(xlabel="Rollout", ylabel="Mean raw training reward", ylim=(0, 1), title="Training batches differ")
    scores = [result["eval_correct_before"], result["eval_correct_after"]]
    population = result["eval_population"]
    axes[1].bar(["Before", "After"], [s/population for s in scores], color=["#777777", "#2a8f62"])
    axes[1].set(ylabel="Held-out accuracy", ylim=(0, 1), title="Same held-out questions")
    for i, score in enumerate(scores):
        axes[1].text(i, score/population + 0.02, f"{score}/{population}", ha="center")
    target = output / "learning.png"
    figure.savefig(target, dpi=160)
    plt.close(figure)
    display(Image(filename=str(target)))
    return target


def paired_examples(run_directory, steps):
    before = read_samples(run_directory / "samples/rollout_eval_0.pt")["samples"]
    after = read_samples(run_directory / f"samples/rollout_eval_{steps-1}.pt")["samples"]
    left = {s["metadata"]["workshop_id"]: s for s in before}
    right = {s["metadata"]["workshop_id"]: s for s in after}
    if set(left) != set(right) or len(left) != len(before) or len(right) != len(after):
        raise ValueError("Before/after populations do not match")
    buckets = {"Improved": [], "Regressed": [], "Still incorrect": []}
    for task_id in sorted(left):
        pair = (left[task_id]["reward"], right[task_id]["reward"])
        category = {(0, 1): "Improved", (1, 0): "Regressed", (0, 0): "Still incorrect"}.get(pair)
        if category is not None:
            buckets[category].append(task_id)
    chosen = [{"category": category, "population": len(ids), "task_id": ids[0],
               "before": left[ids[0]], "after": right[ids[0]]}
              for category, ids in buckets.items() if ids]
    return chosen


def show_examples(run_directory, steps):
    from IPython.display import HTML, display
    snapshots = run_directory / "data/test.jsonl"
    tasks = {row["metadata"]["workshop_id"]: row for row in map(json.loads, snapshots.read_text().splitlines())}
    for pair in paired_examples(run_directory, steps):
        task = tasks[pair["task_id"]]
        question = "\n".join(m["content"] for m in task["messages"])
        body = f'<h4>{html.escape(pair["category"])}: {html.escape(pair["task_id"])}</h4>'
        body += f'<p>{pair["population"]} questions in this category. This is one example.</p>'
        body += '<p>' + html.escape(question) + '</p>'
        body += '<p>Reference answer: <code>' + html.escape(str(task["label"])) + '</code></p>'
        for label, key in (("Before", "before"), ("After", "after")):
            sample = pair[key]
            body += f'<details><summary>{label}: reward {sample["reward"]}, {html.escape(sample["status"])}</summary><pre>'
            body += html.escape(sample["response"]) + '</pre></details>'
        display(HTML(body))
