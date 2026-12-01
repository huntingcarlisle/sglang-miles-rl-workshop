"""Bounded real Miles/Verifiers run; this is an integration diagnostic."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, "/dli/task")
from tools import runtime_identity as provenance
from tools import live_metrics
from tools.process_cleanup import cleanup_owned, wait_gpu_idle
from tools.connector_helpers import append_terminal_observation, connector_asset_lock, model_profile_spec
from verifiers.v1.env import Environment, EnvConfig
import tomllib

ROOT = Path("/opt/workshop-env")
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--model-profile", choices=("core", "larger", "connector", "tools17"), default="core")
p.add_argument("--task-profile", choices=("stock", "tools", "transfer"), default="stock")
p.add_argument("--task-file", type=Path)
p.add_argument("--task-sha256")
p.add_argument("--gpus", type=int, choices=(1, 2), default=1)
a = p.parse_args()
if a.model_profile == "tools17" and a.task_profile != "tools":
    p.error("tools17 is restricted to the tools task profile")
if (a.task_file is not None or a.task_sha256 is not None) and a.task_profile != "transfer":
    p.error("Task files/checksums require --task-profile transfer")
if a.task_file is not None and not a.task_sha256:
    p.error("A learner task file requires its --task-sha256 from the reward controls")
if a.task_profile == "transfer":
    a.output = a.output.resolve()
assert a.steps >= 2
assert os.environ.get("WORKSHOP_DEDICATED_CONTAINER") == "1"
identity = os.environ.get("WORKSHOP_CHILD_RUN_ID") or uuid.uuid4().hex
if uuid.UUID(identity).hex != identity:
    raise ValueError("Invalid child run identity")
repo = Path("/dli/task")
(repo / ".cache").mkdir(exist_ok=True)
run_lock = (repo / ".cache/active-run.lock").open("a+")
try:
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise RuntimeError("Another workshop run is active; wait for it or interrupt its notebook cell first.")
quarantine = repo / ".cache/needs-cleanup"
if quarantine.exists():
    raise RuntimeError("Previous cleanup was not verified; reset this dedicated lab before retrying.")
assert not wait_gpu_idle(), "GPU work already exists on this dedicated seat"
a.output.mkdir(parents=True, exist_ok=False)
(a.output / "samples").mkdir()
(a.output / "source").mkdir()
config_path = ROOT / ("tool-env.toml" if a.task_profile == "tools" else "env.toml")
extra_sources = []
model_spec = model_profile_spec(a.model_profile)
model_asset_lock = connector_asset_lock(a.model_profile) if a.model_profile in ("connector", "tools17") else None
if model_asset_lock is not None:
    extra_sources.append(model_spec["lock"])
if a.task_profile == "transfer":
    from tools.connector_helpers import snapshot_transfer_config
    config_path = snapshot_transfer_config(ROOT / "transfer-env.toml", a.task_file or ROOT / "transfer-tasks.json",
                                          a.output / "source", a.task_sha256)
    extra_sources += [a.output / "source/transfer-tasks.json", a.output / "source/transfer-env-template.toml"]
config = EnvConfig.model_validate(tomllib.loads(config_path.read_text()))
source_hashes = {}
for source_path in [Path(__file__), config_path, ROOT / "workshop_code_task.py", ROOT / "vendor-manifest.json", ROOT / "harness-uv.lock", repo / "tools/connector_helpers.py", *extra_sources]:
    raw = source_path.read_bytes()
    (a.output / "source" / source_path.name).write_bytes(raw)
    source_hashes[source_path.name] = hashlib.sha256(raw).hexdigest()
tasks = Environment(config).taskset.load()
(a.output / "tasks.json").write_text(json.dumps([task.data.model_dump() for task in tasks], indent=2) + "\n")
assert len(tasks) == 3
subprocess.run([sys.executable, "/dli/task/tools/preflight.py"], check=True)
subprocess.run([sys.executable, "/dli/task/tools/assets.py", "verify", "--root", "/dli/task/.cache/assets"], check=True)
model_path = str(model_spec["checkpoint"])
model_id = model_spec["model_id"]
if a.model_profile == "larger":
    subprocess.run([sys.executable, "/dli/task/tools/assets.py", "verify", "--root", "/dli/task/.cache/scaling-assets", "--lock", "/dli/task/ops/scaling-assets.json"], check=True)
elif a.model_profile in ("connector", "tools17"):
    subprocess.run([sys.executable, "/dli/task/tools/assets.py", "verify", "--root", str(model_spec["checkpoint"].parent), "--lock", str(model_spec["lock"])], check=True)
alias = Path("/dli/task/.cache") / ("models--Qwen--" + model_id)
if not alias.exists():
    alias.symlink_to(model_path)
assert alias.resolve() == Path(model_path).resolve()
from verifiers_rollout import _renderer_identity
assert _renderer_identity(str(alias)) == "Qwen/" + model_id
argv = [sys.executable, "/root/miles/train.py", "--train-backend", "fsdp",
    "--hf-checkpoint", model_path,
    "--sglang-tokenizer-path", str(alias),
    "--actor-num-nodes", "1", "--actor-num-gpus-per-node", "1",
    "--num-gpus-per-node", str(a.gpus), "--rollout-num-gpus-per-engine", "1",
    "--rollout-function-path", "verifiers_rollout.VerifiersRolloutFn", "--disable-rollout-global-dataset",
    "--apply-chat-template-kwargs", '{"enable_thinking": false}',
    "--num-rollout", str(a.steps), "--rollout-batch-size", "3", "--n-samples-per-prompt", "4",
    "--over-sampling-batch-size", "3", "--global-batch-size", "12", "--rollout-shuffle",
    "--rollout-max-response-len", "1024", "--max-seq-len", "8192", "--rollout-temperature", "0.8",
    "--eval-interval", str(a.steps + 1), "--eval-prompt-data", "code-golf", str(config_path),
    "--n-samples-per-eval-prompt", "2", "--eval-max-response-len", "1024", "--eval-temperature", "0.8",
    "--reward-key", "correct", "--eval-reward-key", "correct",
    "--advantage-estimator", "grpo", "--kl-loss-coef", "0", "--kl-coef", "0", "--entropy-coef", "0",
    "--eps-clip", "0.2", "--eps-clip-high", "0.28", "--optimizer", "adam", "--lr", "1e-6",
    "--lr-decay-style", "constant", "--weight-decay", "0.1", "--adam-beta1", "0.9", "--adam-beta2", "0.98",
    "--gradient-checkpointing", "--attn-implementation", "flash_attention_3", "--use-dynamic-batch-size",
    "--max-tokens-per-gpu", "4096", "--update-weight-buffer-size", "536870912",
    "--sglang-mem-fraction-static", "0.5", "--sglang-attention-backend", "fa3", "--sglang-chunked-prefill-size", "2048",
    "--seed", "1234", "--rollout-seed", "1234", "--save-debug-rollout-data", str(a.output / "samples/rollout_{rollout_id}.pt"),
    "--save-debug-event-data", str(a.output / "events"), "--log-inference-engine-weight-checksums"]
argv += ["--colocate"] if a.gpus == 1 else ["--rollout-num-gpus", "1"]
if a.model_profile in ("connector", "tools17"):
    argv += ["--fsdp-cpu-offload"]
argv += live_metrics.native_arguments(a.output)
env = dict(os.environ, WORKSHOP_CHILD_RUN_ID=identity, RAY_ADDRESS="auto", PYTHONUNBUFFERED="1", VERIFIERS_CONFIG=str(config_path))
env.pop("JUPYTER_TOKEN", None)
metrics_binding = live_metrics.prepare_native(a.output, identity, env)
env["PYTHONPATH"] = os.pathsep.join([str(repo), *[p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(repo)]])
cache = Path("/dli/task/.cache/kernels")
env.update({"SGLANG_CACHE_DIR": str(cache / "sglang"), "SGLANG_JIT_CACHE_DIR": str(cache / "sglang/jit"),
    "SGLANG_CUTE_AOT_CACHE_DIR": str(cache / "cute_aot"), "FLASHINFER_WORKSPACE_BASE": str(cache),
    "TILELANG_CACHE_DIR": str(cache / "tilelang"), "TRITON_CACHE_DIR": str(cache / "triton"),
    "CUDA_CACHE_PATH": str(cache / "cuda"), "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor")})
receipt = {"model_profile": a.model_profile, "task_profile": a.task_profile, "source_sha256": source_hashes, "command": argv, **provenance.fields(), "child_run_id": identity, "live_metrics": metrics_binding,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "hardware": json.loads(Path("/dli/task/artifacts/runtime-preflight.json").read_text()),
    "task_manifest_sha256": hashlib.sha256((a.output / "tasks.json").read_bytes()).hexdigest(),
    "scope": "Three existing environment tasks with the selected prompt profile; correctness-selected reward; not held-out generalization or workshop qualification"}
if model_asset_lock is not None:
    receipt["model_asset_lock"] = model_asset_lock
def save():
    temp = a.output / "run.json.tmp"
    temp.write_text(json.dumps(receipt, indent=2) + "\n")
    temp.replace(a.output / "run.json")
def stop_signal(signum, frame):
    raise KeyboardInterrupt(str(signum))
signal.signal(signal.SIGTERM, stop_signal)
save();started=time.monotonic();sampler=None;job=None;code=1
try:
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu", "--format=csv,noheader,nounits", "--loop-ms=250", "--filename="+str(a.output/"gpu.csv")], env=dict(env,TZ="UTC"))
    subprocess.run(["ray", "start", "--head", "--node-ip-address=127.0.0.1", "--num-gpus="+str(a.gpus), "--object-store-memory=2147483648", "--disable-usage-stats"], env={k:v for k,v in env.items() if k!="RAY_ADDRESS"},check=True,timeout=120)
    with (a.output/"train.log").open("w") as log:
        job=subprocess.Popen(argv,env=env,cwd="/root/miles",stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        code=live_metrics.wait_for_native(job,metrics_binding,900)
    receipt["training_process_finished_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
except BaseException as error:
    receipt["error"]={"type":type(error).__name__,"message":str(error)}
    raise
finally:
    signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN)
    errors=[]
    try:
        if job is not None and job.poll() is None:
            os.killpg(job.pid,signal.SIGTERM)
            try:job.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(job.pid,signal.SIGKILL);job.wait(timeout=10)
    except Exception as error:errors.append(str(error))
    sampler_stopped = False
    try:
        if sampler is not None:
            if sampler.poll() is None: sampler.terminate()
            sampler.wait(timeout=10)
            sampler_stopped = True
    except Exception as error:errors.append("sampler cleanup: " + str(error))
    try:
        if not sampler_stopped:
            raise RuntimeError("Periodic sampler did not start/stop successfully")
        receipt["terminal_gpu_observation"] = append_terminal_observation(a.output / "gpu.csv", a.gpus, env)
    except Exception as error:
        receipt["terminal_gpu_observation"] = {"status": "failed", "error": type(error).__name__ + ": " + str(error)}
        errors.append("terminal GPU observation: " + str(error))
    try:
        stopped=subprocess.run(["ray","stop","--force"],timeout=60,check=False)
        if stopped.returncode:errors.append("Ray stop exit "+str(stopped.returncode))
    except Exception as error:errors.append(str(error))
    try:
        owned=cleanup_owned(identity);gpu=wait_gpu_idle()
        if owned or gpu:errors.append("survivors: "+str({"owned":owned,"gpu":gpu}))
    except Exception as error:errors.append(str(error))
    if errors:
        quarantine.write_text("Cleanup not verified for " + str(a.output) + "\n")
    else:
        quarantine.unlink(missing_ok=True)
    try:receipt["live_metrics"]=live_metrics.finalize_native(metrics_binding)
    except Exception as error:
        receipt["live_metrics_error"]=type(error).__name__+": "+str(error);code=code or 1
    receipt.update(exit_code=code if not errors else 1,cleanup_errors=errors,elapsed_seconds=time.monotonic()-started,finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    save()
raise SystemExit(receipt["exit_code"])
