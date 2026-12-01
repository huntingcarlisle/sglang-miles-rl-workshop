#!/usr/bin/env python3
"""Runtime receipt and positive/negative grader checks, before any training."""
import importlib.metadata
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
(root / "artifacts").mkdir(exist_ok=True)
(root / "artifacts/runtime-preflight.json").unlink(missing_ok=True)
started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
sys.path.insert(0, str(root))
from tools import runtime_profile
selected_profile = runtime_profile.read_profile()

import torch
from miles.rollout.rm_hub.math_utils import grade_answer_verl
lock = json.loads((root / "ops/versions.json").read_text())
expected_gpus = selected_profile["gpus"]
if torch.cuda.device_count() != expected_gpus:
    raise RuntimeError("Visible GPU count differs from the seat profile")
import transformer_engine
inventory = []
for index in range(expected_gpus):
    properties = torch.cuda.get_device_properties(index)
    if "H100" not in properties.name:
        raise RuntimeError("This qualification profile requires H100 devices")
    inventory.append({"index": index, "name": properties.name, "uuid": str(properties.uuid),
                      "total_memory_bytes": properties.total_memory,
                      "capability": list(torch.cuda.get_device_capability(index))})
    assert (torch.tensor([2.0], device=f"cuda:{index}") * 3).item() == 6
if len({gpu["uuid"] for gpu in inventory}) != expected_gpus:
    raise RuntimeError("GPU identities are not distinct")
receipt = {"started_at": started_at, "driver_inventory": subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,driver_version", "--format=csv,noheader"], text=True).splitlines(),
           "loaded_libcuda": sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libcuda.so" in line}),
           "gpu_inventory": inventory, "gpu_count": torch.cuda.device_count(), "python": sys.version, "torch_cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
           "packages": {}, "source_commits": {}}
for name in ("torch", "sglang", "transformers", "ray", "pyarrow", "flash-attn", "flashinfer-python"):
    receipt["packages"][name] = importlib.metadata.version(name)
for name, path in (("miles", "/root/miles"), ("sglang", "/sgl-workspace/sglang"), ("megatron", "/root/Megatron-LM")):
    value = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    receipt["source_commits"][name] = value
    if value != lock[name]["commit"]:
        print(json.dumps(receipt, indent=2), flush=True)
        raise RuntimeError(name + " source commit differs from release lock")
assert (torch.tensor([2.0], device="cuda") * 3).item() == 6
checks = {"correct_boxed": grade_answer_verl(r"\boxed{2}", "2"),
          "wrong_boxed": grade_answer_verl(r"\boxed{3}", "2"),
          "correct_unboxed": grade_answer_verl("2", "2")}
assert checks == {"correct_boxed": True, "wrong_boxed": False, "correct_unboxed": False}, checks
receipt["grader_controls"] = checks
receipt["gpu_profile"] = runtime_profile.compare_preflight(receipt, selected_profile)
(root / "artifacts").mkdir(exist_ok=True)
(root / "artifacts/runtime-preflight.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
