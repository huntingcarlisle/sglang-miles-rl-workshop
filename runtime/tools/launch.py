#!/usr/bin/env python3
"""Launch the released Miles driver inside a dedicated workshop container."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import uuid

if __package__:
    from .process_cleanup import cleanup_owned, wait_gpu_idle
    from .connector_helpers import append_terminal_observation
else:
    from process_cleanup import cleanup_owned, wait_gpu_idle
    from connector_helpers import append_terminal_observation


SCHEDULES = ("baseline", "matched-sync", "matched-async")


from tools import runtime_identity as provenance
from tools import live_metrics

def schedule_options(args):
    """Return only the native driver/options changed by the scheduling experiment."""
    schedule = getattr(args, "schedule", "baseline")
    if schedule not in SCHEDULES:
        raise ValueError("Unknown schedule: " + str(schedule))
    if schedule == "baseline":
        return "train.py", []
    if schedule == "matched-async" and args.gpus != 2:
        raise ValueError("matched-async requires --gpus 2 (one trainer and one rollout GPU)")
    extra = ["--use-rollout-logprobs", "--update-weight-transfer-mode", "broadcast",
             "--update-weights-interval", "1", "--pause-generation-mode", "retract"]
    if schedule == "matched-sync":
        return "train.py", extra
    return "train_async.py", extra + [
        "--fully-async", "--async-max-concurrent-samples", str(args.prompts * args.samples),
        "--async-data-buffer-capacity-factor", "2", "--max-weight-staleness", "2",
        "--async-unused-samples-handler", "drop"]


def command(args):
    train_script, schedule_args = schedule_options(args)
    model = (args.assets if args.model_profile == "core" else args.assets.parent / "scaling-assets") / "model"
    argv = [sys.executable, str(args.miles / train_script),
        "--train-backend", "fsdp", "--hf-checkpoint", str(model),
        "--actor-num-nodes", "1", "--actor-num-gpus-per-node", "1",
        "--num-gpus-per-node", str(args.gpus), "--rollout-num-gpus-per-engine", "1",
        "--prompt-data", str(args.data / "train.jsonl"), "--input-key", "messages", "--label-key", "label",
        "--apply-chat-template", "--apply-chat-template-kwargs", '{"enable_thinking": false}',
        "--rm-type", "math", "--rollout-shuffle", "--num-rollout", str(args.steps),
        "--rollout-batch-size", str(args.prompts), "--n-samples-per-prompt", str(args.samples),
        "--global-batch-size", str(args.prompts * args.samples),
        "--rollout-max-response-len", str(args.response_tokens), "--rollout-temperature", "1",
        "--eval-interval", str(args.steps + 1), "--eval-prompt-data", "gsm8k", str(args.data / "test.jsonl"),
        "--n-samples-per-eval-prompt", "1", "--eval-max-response-len", str(args.response_tokens),
        "--eval-temperature", "0", "--eval-top-k", "1",
        "--advantage-estimator", "grpo", "--kl-loss-coef", "0", "--kl-coef", "0", "--entropy-coef", "0",
        "--eps-clip", "0.2", "--eps-clip-high", "0.28",
        "--optimizer", "adam", "--lr", str(args.learning_rate), "--lr-decay-style", "constant",
        "--weight-decay", "0.1", "--adam-beta1", "0.9", "--adam-beta2", "0.98",
        "--gradient-checkpointing", "--attn-implementation", "flash_attention_3",
        "--use-dynamic-batch-size", "--max-tokens-per-gpu", "4096",
        "--update-weight-buffer-size", "536870912",
        "--sglang-mem-fraction-static", "0.5", "--sglang-attention-backend", "fa3",
        "--sglang-chunked-prefill-size", "2048", "--seed", "1234", "--rollout-seed", "1234",
        "--save-debug-rollout-data", str(args.output / "samples" / "rollout_{rollout_id}.pt"),
        "--save-debug-event-data", str(args.output / "events"), "--log-inference-engine-weight-checksums"]
    tracking = getattr(args, "native_tensorboard", None)
    logging_args = live_metrics.native_arguments(args.output) if tracking is None else (["--use-tensorboard"] if tracking else [])
    return argv + (["--colocate"] if args.gpus == 1 else ["--rollout-num-gpus", "1"]) + schedule_args + logging_args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, choices=(1, 2), required=True)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--model-profile", choices=("core", "larger"), default="core")
    p.add_argument("--schedule", choices=SCHEDULES, default="baseline",
                   help="baseline preserves the rehearsed recipe; matched profiles use rollout logprobs")
    p.add_argument("--prompts", type=int, default=8)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--response-tokens", type=int, default=1024)
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--timeout-seconds", type=int, default=1800)
    p.add_argument("--miles", type=Path, default=Path("/root/miles"))
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--print-command", action="store_true")
    args = p.parse_args()
    try:
        schedule_options(args)
    except ValueError as error:
        p.error(str(error))
    if args.steps < 2 or args.prompts < 1 or args.samples < 2 or args.response_tokens < 1:
        p.error("need >=2 steps (distinct baseline/final dumps), >=1 prompt, >=2 samples, and positive response length")
    args.assets = args.assets.resolve(); args.data = args.data.resolve(); args.output = args.output.resolve()
    argv = command(args)
    if args.print_command:
        print(json.dumps(argv)); return
    if os.environ.get("WORKSHOP_DEDICATED_CONTAINER") != "1":
        raise RuntimeError("launch only inside the dedicated workshop container")
    repo = Path(__file__).resolve().parents[1]
    (repo / ".cache").mkdir(exist_ok=True)
    run_lock = (repo / ".cache/active-run.lock").open("a+")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another workshop run is active; wait for it or interrupt its notebook cell first.")
    quarantine = repo / ".cache/needs-cleanup"
    if quarantine.exists():
        raise RuntimeError("Previous cleanup was not verified; reset this dedicated lab before retrying.")
    def terminate(signum, frame):
        raise KeyboardInterrupt("run interrupted by signal " + str(signum))
    signal.signal(signal.SIGTERM, terminate)
    lock = json.loads((repo / "ops/versions.json").read_text())
    actual = subprocess.check_output(["git", "-C", str(args.miles), "rev-parse", "HEAD"], text=True).strip()
    if actual != lock["miles"]["commit"]:
        raise RuntimeError("Miles source commit differs from workshop lock: " + actual)
    subprocess.run([sys.executable, str(repo / "tools/assets.py"), "verify", "--root", str(args.assets)], check=True)
    model_lock = lock
    if args.model_profile == "larger":
        model_lock = json.loads((repo / "ops/scaling-assets.json").read_text())
        subprocess.run([sys.executable, str(repo / "tools/assets.py"), "verify", "--root", str(args.assets.parent / "scaling-assets"), "--lock", str(repo / "ops/scaling-assets.json")], check=True)
    for filename in ("train.jsonl", "test.jsonl", "manifest.json"):
        if not (args.data / filename).is_file():
            raise FileNotFoundError(args.data / filename)
    data_manifest = json.loads((args.data / "manifest.json").read_text())
    prompt_sets = {}
    for split in ("train", "test"):
        raw = (args.data / (split + ".jsonl")).read_bytes()
        expected = data_manifest["splits"][split]
        if hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError("prepared data checksum mismatch: " + split)
        rows = [json.loads(line) for line in raw.decode().splitlines()]
        if len(rows) != expected["rows"] or not rows:
            raise ValueError("prepared data count mismatch: " + split)
        ids = [row["metadata"]["workshop_id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate task IDs: " + split)
        prompt_sets[split] = {json.dumps(row["messages"], sort_keys=True) for row in rows}
        for row in rows:
            if not row["messages"] or row["label"] is None:
                raise ValueError("missing task content")
    if prompt_sets["train"] & prompt_sets["test"]:
        raise ValueError("training and held-out prompts overlap")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "samples").mkdir()
    (args.output / "data").mkdir()
    for filename in ("train.jsonl", "test.jsonl", "manifest.json"):
        shutil.copyfile(args.data / filename, args.output / "data" / filename)
    from miles.utils.processing_utils import load_tokenizer
    from miles.utils.chat_template_utils import apply_chat_template
    model_path = argv[argv.index("--hf-checkpoint") + 1]
    tokenizer = load_tokenizer(model_path, chat_template_path=None, trust_remote_code=True)
    rendered = {}
    for split in ("train", "test"):
        rendered[split] = {}
        for row in map(json.loads, (args.data / (split + ".jsonl")).read_text().splitlines()):
            rendered[split][row["metadata"]["workshop_id"]] = {
                "label": row["label"],
                "prompt": apply_chat_template(row["messages"], tokenizer=tokenizer, tools=None,
                    tokenize=False, add_generation_prompt=True, enable_thinking=False)}
    rendered_path = args.output / "data/rendered-prompts.json"
    rendered_path.write_text(json.dumps(rendered, sort_keys=True) + "\n")
    env = os.environ.copy()
    env.pop("JUPYTER_TOKEN", None)
    child_run_id = os.environ.get("WORKSHOP_CHILD_RUN_ID") or uuid.uuid4().hex
    if uuid.UUID(child_run_id).hex != child_run_id:
        raise ValueError("Invalid child run identity")
    env["WORKSHOP_CHILD_RUN_ID"] = child_run_id
    metrics_binding = live_metrics.prepare_native(args.output, child_run_id, env)
    cache = repo / ".cache" / "kernels"
    env.update({"PYTHONPATH": str(args.miles), "PYTHONUNBUFFERED": "1", "RAY_ADDRESS": "auto",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "WANDB_MODE": "disabled", "RAY_USAGE_STATS_ENABLED": "0", "SGLANG_USE_SGL_FA3_KERNEL": "1",
        "SGLANG_CACHE_DIR": str(cache / "sglang"), "SGLANG_JIT_CACHE_DIR": str(cache / "sglang/jit"),
        "SGLANG_CUTE_AOT_CACHE_DIR": str(cache / "cute_aot"), "FLASHINFER_WORKSPACE_BASE": str(cache),
        "TILELANG_CACHE_DIR": str(cache / "tilelang"), "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"), "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor")})
    hardware_path = repo / "artifacts/runtime-preflight.json"
    hardware = json.loads(hardware_path.read_text()) if hardware_path.exists() else None
    if hardware is not None and "gpu_count" in hardware and hardware["gpu_count"] != args.gpus:
        raise ValueError("Runtime hardware receipt disagrees with the requested GPU profile")
    receipt = {"hardware": hardware, "command": argv, "miles_commit": actual, **provenance.fields(), "data_manifest": data_manifest,
        "rendered_prompts_sha256": hashlib.sha256(rendered_path.read_bytes()).hexdigest(),
        "asset_lock": lock["assets"], "model_asset_lock": model_lock["assets"], "model_profile": args.model_profile, "schedule": args.schedule, "child_run_id": child_run_id,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "live_metrics": metrics_binding,
        "measurement_scope": "launcher wall time; sampled device memory at 250ms; no success inference from exit0"}
    temporary_receipt = args.output / "run.json.tmp"
    temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary_receipt.replace(args.output / "run.json")
    start = time.monotonic(); sampler = None; process = None; code = 1
    try:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=250", "--filename=" + str(args.output / "gpu.csv")], env={**env, "TZ": "UTC"})
        subprocess.run(["ray", "start", "--head", "--node-ip-address=127.0.0.1", "--num-gpus=" + str(args.gpus),
            "--object-store-memory=2147483648", "--disable-usage-stats"],
            env={key: value for key, value in env.items() if key != "RAY_ADDRESS"}, check=True, timeout=120)
        with (args.output / "train.log").open("w") as log:
            process = subprocess.Popen(argv, cwd=args.miles, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = live_metrics.wait_for_native(process, metrics_binding, args.timeout_seconds)
            receipt["training_process_finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    except BaseException as error:
        receipt["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        cleanup_errors = []
        try:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=10)
        except Exception as error:
            cleanup_errors.append("train cleanup: " + str(error))
        sampler_was_live = sampler is not None and sampler.poll() is None
        sampler_stopped = False
        try:
            if sampler is not None:
                if sampler.poll() is None:
                    sampler.terminate()
                sampler.wait(timeout=10)
                sampler_stopped = True
        except Exception as error:
            cleanup_errors.append("sampler cleanup: " + str(error))
        try:
            if not sampler_stopped:
                raise RuntimeError("Periodic sampler did not start/stop successfully")
            receipt["terminal_gpu_observation"] = append_terminal_observation(args.output / "gpu.csv", args.gpus, env)
        except Exception as error:
            receipt["terminal_gpu_observation"] = {"status": "failed", "error": type(error).__name__ + ": " + str(error)}
            cleanup_errors.append("terminal GPU observation: " + str(error))
        try:
            stopped = subprocess.run(["ray", "stop", "--force"], check=False, timeout=60)
            if stopped.returncode:
                cleanup_errors.append("ray stop exit: " + str(stopped.returncode))
        except Exception as error:
            cleanup_errors.append("ray cleanup: " + str(error))
        gpu_idle = False
        try:
            remaining_owned = cleanup_owned(child_run_id)
            if remaining_owned:
                cleanup_errors.append("owned processes remain: " + str(remaining_owned))
            remaining_gpu = wait_gpu_idle()
            gpu_idle = not remaining_gpu
            if remaining_gpu:
                cleanup_errors.append("GPU compute processes remain: " + str(remaining_gpu))
        except Exception as error:
            cleanup_errors.append("cleanup verification: " + str(error))
        if cleanup_errors:
            quarantine.write_text("Cleanup not verified for " + str(args.output) + "\n")
            code = code or 1
        else:
            quarantine.unlink(missing_ok=True)
        try:
            receipt["live_metrics"] = live_metrics.finalize_native(metrics_binding)
        except Exception as error:
            receipt["live_metrics_error"] = type(error).__name__ + ": " + str(error)
            code = code or 1
        gpu_file = args.output / "gpu.csv"
        receipt.update({"exit_code": code, "elapsed_seconds": time.monotonic()-start,
            "cleanup_errors": cleanup_errors, "gpu_idle_after_cleanup": gpu_idle, "sampler_live_at_train_end": sampler_was_live,
            "gpu_samples_present": gpu_file.is_file() and gpu_file.stat().st_size > 0,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
        temporary_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary_receipt.replace(args.output / "run.json")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
