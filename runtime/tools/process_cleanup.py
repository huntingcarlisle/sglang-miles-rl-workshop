"""Clean only child processes carrying this launcher's unique run identity."""
import os
import json
import signal
import subprocess
import time


def cleanup_owned(run_id):
    import psutil
    if not run_id or os.environ.get("WORKSHOP_DEDICATED_CONTAINER") != "1":
        raise RuntimeError("Owned cleanup requires a dedicated workshop container and a run ID")
    def scan():
        owned = []
        for process in psutil.process_iter():
            try:
                if process.pid != os.getpid() and process.status() != psutil.STATUS_ZOMBIE and process.environ().get("WORKSHOP_CHILD_RUN_ID") == run_id:
                    owned.append(process)
            except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
                continue
        return owned
    deadline = time.monotonic() + 12
    while True:
        owned = scan()
        if not owned:
            return []
        if time.monotonic() >= deadline:
            return [p.pid for p in owned]
        for process in owned:
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        _, remaining = psutil.wait_procs(owned, timeout=2)
        for process in remaining:
            try:
                process.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(remaining, timeout=2)


def gpu_compute_pids():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            text=True, capture_output=True, check=True, timeout=10)
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def wait_gpu_idle(seconds=5):
    deadline = time.monotonic() + seconds
    while True:
        remaining = gpu_compute_pids()
        if not remaining or time.monotonic() >= deadline:
            return remaining
        time.sleep(0.25)


def recover_launcher(process, run_id, output, quarantine):
    """Verify owned cleanup, including an interrupted spawn with no process handle.

    The caller retains run_id before attempting Popen. If construction raises
    before returning a handle, ownership scanning still finds marked processes;
    no process group is guessed from an absent handle.
    """
    quarantine.write_text("Abnormal launcher exit; recovery in progress\n")
    output.mkdir(parents=True, exist_ok=True)
    result = {"status": "unverified", "child_run_id": run_id, "errors": []}
    try:
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        result["remaining_owned"] = cleanup_owned(run_id)
        result["remaining_gpu"] = wait_gpu_idle()
        if not result["remaining_owned"] and not result["remaining_gpu"]:
            result["status"] = "verified idle"
            quarantine.unlink(missing_ok=True)
    except BaseException as error:
        result["errors"].append(type(error).__name__ + ": " + str(error))
        raise
    finally:
        temporary = output / "interruption.json.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(output / "interruption.json")
    return result
