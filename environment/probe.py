"""CPU qualification of the released environment; no model generation or training."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/code_golf_v1"))
sys.path.insert(0, "/root/miles/examples/experimental/verifiers")
os.environ.setdefault("UV_CACHE_DIR", str(ROOT / "uv-cache"))
os.environ.setdefault("UV_PYTHON", "/opt/sglang/bin/python3")
os.environ["UV_PYTHON_DOWNLOADS"] = "never"
PROTECTED = {'torch': '2.14.1+cu130', 'sglang': '0.5.24.dev96+gfd01715', 'transformers': '5.19.0', 'ray': '2.58.1', 'pyarrow': '26.0.0', 'flash-attn': '2.7.4.post1', 'flashinfer-python': '0.7.2', 'openai': '2.8.0'}


def identities():
    actual = {name: importlib.metadata.version(name) for name in PROTECTED}
    assert actual == PROTECTED, actual
    assert subprocess.check_output(["git", "-C", "/root/miles", "rev-parse", "HEAD"], text=True).strip() == "8e419cc739fb09b5f21085aeacc7f6fd951084e1"
    manifest = json.loads((ROOT / "vendor-manifest.json").read_text())
    for name, expected in manifest["files"].items():
        assert hashlib.sha256((ROOT / "vendor/code_golf_v1" / name).read_bytes()).hexdigest() == expected
    uv = Path(shutil.which("uv") or "missing-uv").resolve()
    assert uv.is_file(), "The pinned base must supply uv before offline runtime use"
    return {"protected_packages": actual, "uv_path": str(uv), "uv_sha256": hashlib.sha256(uv.read_bytes()).hexdigest(), "uv_version": subprocess.check_output([str(uv), "--version"], text=True).strip()}


def prepare():
    before = identities()
    from verifiers.v1.harnesses.default.harness import PROGRAM_SOURCE
    source = PROGRAM_SOURCE.encode()
    digest = hashlib.sha256(source).hexdigest()
    script = Path("/tmp/vf-scripts") / (digest + ".py")
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_bytes(source)
    frozen_lock = ROOT / "harness-uv.lock"
    assert frozen_lock.is_file(), "The reviewed harness lock must be staged before building"
    lock = Path(str(script) + ".lock")
    shutil.copyfile(frozen_lock, lock)
    subprocess.run([before["uv_path"], "sync", "--script", str(script), "--locked", "--no-config"], check=True, timeout=300)
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == hashlib.sha256(frozen_lock.read_bytes()).hexdigest()
    assert lock.is_file(), "UV script lock was not written"
    shutil.copyfile(lock, ROOT / "harness-uv.lock")
    result = {**before, "program_sha256": digest, "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(), "scope": "Build-time cache preparation only; offline behavior remains to be tested"}
    (ROOT / "prepare-receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


async def check(negative_cache=False):
    import psutil
    from verifiers.v1.env import Environment, EnvConfig
    from verifiers.v1.runtimes.subprocess import SubprocessRuntime, SubprocessConfig
    from verifiers.v1.harnesses.default.harness import PROGRAM_SOURCE
    from verifiers_rollout import _trace_eval_reward

    before = identities()
    assert os.environ.get("UV_OFFLINE") == "1", "Offline probe requires UV_OFFLINE=1 and Docker --network none"
    config = EnvConfig.model_validate(tomllib.loads((ROOT / "env.toml").read_text()))
    env = Environment(config)
    tasks = env.taskset.load()
    assert [task.data.name for task in tasks] == ["simple-sum", "fibonacci", "reverse-str"]
    result = {"scope": "CPU plugin/scoring/timeout/harness checks only; no generated trajectory or RL update", "task_names": [task.data.name for task in tasks], "identities": before, "cases": []}
    runtime = SubprocessRuntime(SubprocessConfig())
    await runtime.start()
    workdir = runtime.workdir
    try:
        if negative_cache:
            empty = Path(tempfile.mkdtemp(prefix="workshop-empty-uv-"))
            os.environ["UV_CACHE_DIR"] = str(empty)
            try:
                try:
                    await asyncio.wait_for(env.harness.setup(runtime), timeout=40)
                except RuntimeError as error:
                    result["offline_missing_cache_rejected"] = True
                    result["expected_error"] = str(error)
                else:
                    raise AssertionError("An empty offline UV cache unexpectedly prepared the harness")
            finally:
                shutil.rmtree(empty)
            return result
        started = time.monotonic()
        await asyncio.wait_for(env.harness.setup(runtime), timeout=40)
        program = await runtime.prepare_uv_script(PROGRAM_SOURCE, {})
        help_result = await asyncio.wait_for(runtime.run([*program, "--help"], {}), timeout=15)
        assert help_result.exit_code == 0 and "--base-url" in help_result.stdout
        result["offline_harness_setup_seconds"] = time.monotonic() - started
        task = tasks[0]
        fixtures = []
        for name, code, expected in [("correct", "print(sum(range(1,101)))", 1.0), ("wrong", "print(0)", 0.0), ("malformed", "def broken(:", 0.0), ("empty", "", 0.0)]:
            trace = SimpleNamespace(last_reply=code, metrics={})
            trace.metrics = await asyncio.wait_for(task.evaluate(trace, runtime), timeout=5)
            score = await task.correct(trace)
            assert score == expected, (name, score)
            fixtures.append(trace)
            result["cases"].append({"name": name, "correct": score, "metrics": trace.metrics})
        bonuses = await task.most_concise(fixtures[:2])
        assert bonuses[1] == 1.0 and fixtures[1].metrics["passed"] == 0.0
        selected = SimpleNamespace(rewards={"correct": 0.0, "most_concise": 1.0}, reward=0.5, has_error=False)
        assert _trace_eval_reward(selected, "correct") == 0.0
        result["wrong_program_receives_brevity_bonus"] = True
        result["released_miles_correct_reward_selection"] = True
        timeout_trace = SimpleNamespace(last_reply="import os,time\nopen('control.pid','w').write(str(os.getpid()))\ntime.sleep(60)")
        try:
            await asyncio.wait_for(task.evaluate(timeout_trace, runtime), timeout=2)
        except asyncio.TimeoutError:
            pid = int((runtime.workdir / "control.pid").read_text())
            for _ in range(20):
                if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                    break
                await asyncio.sleep(0.1)
            else:
                raise AssertionError("Timeout control left its child alive")
            result["timeout_child_terminated"] = True
        else:
            raise AssertionError("Timeout control unexpectedly finished")
        after = identities()
        assert after == before, "Runtime preparation changed a protected package or UV binary"
        result["identities_unchanged"] = True
        return result
    finally:
        await runtime.stop()
        assert not workdir.exists(), "Runtime working directory survived cleanup"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--negative-cache", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        result = asyncio.run(check(args.negative_cache))
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
