#!/usr/bin/env python3
"""Prepare only the frozen UV script/cache, never rewrite mounted source locks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def main():
    from verifiers.v1.harnesses.default.harness import PROGRAM_SOURCE
    if os.environ.get("UV_OFFLINE") != "1":
        raise RuntimeError("Use the exported offline UV cache")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Measured UV executable must be supplied before harness preparation")
    digest = hashlib.sha256(PROGRAM_SOURCE.encode()).hexdigest()
    if digest != "f6d8eab3ce7deba681d71500ee15b50259a37e3c606436e0c9725fd3c9198452":
        raise RuntimeError("Frozen Verifiers harness source changed")
    script = Path("/tmp/vf-scripts") / (digest + ".py")
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(PROGRAM_SOURCE)
    lock = Path(str(script) + ".lock")
    shutil.copyfile("/opt/workshop-env/harness-uv.lock", lock)
    subprocess.run([uv, "sync", "--script", str(script), "--locked", "--no-config", "--offline"], check=True, timeout=300)
    if lock.read_bytes() != Path("/opt/workshop-env/harness-uv.lock").read_bytes():
        raise RuntimeError("UV changed the frozen harness lock")
    print(json.dumps({"native_run": False, "harness_source_sha256": digest,
        "harness_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest(),
        "uv_path": uv, "uv_sha256": hashlib.sha256(Path(uv).read_bytes()).hexdigest(),
        "scope": "Offline script environment preparation only; CPU harness controls remain required"}))


if __name__ == "__main__":
    main()
