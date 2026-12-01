#!/usr/bin/env python3
"""Read installed-image metadata without importing GPU packages or using the network."""
import argparse
import datetime
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import subprocess
import sys

CHECKOUTS = {
    "miles": ("/root/miles", "8e419cc739fb09b5f21085aeacc7f6fd951084e1"),
    "sglang": ("/sgl-workspace/sglang", "fd017154ad278e753c47ee376de611561e2455ea"),
    "megatron": ("/root/Megatron-LM", "809217f40d60ea671aa9958fcdbc754b33758e42"),
}
EXPECTED_VERSIONS = {
    "miles": "0.2.0", "openai": "2.8.0",
    "flashinfer-python": "0.7.2", "transformers": "5.19.0",
}
REQUIRED = tuple(EXPECTED_VERSIONS) + (
    "sglang", "megatron-core", "torch", "ray", "pyarrow", "flash-attn", "tensorboard",
)


def checkout_record(root, expected):
    root = Path(root).resolve()
    record = {"path": str(root), "expected_commit": expected,
              "observed_commit": None, "tracked_clean": None, "ok": False}
    try:
        def git(*args):
            return subprocess.run(
                ["git", "--no-optional-locks", "-C", str(root), *args],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, check=True, timeout=15,
            ).stdout.strip()
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            record["error"] = "path_is_not_checkout_root"
            return record
        head = git("rev-parse", "HEAD")
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            record["error"] = "invalid_commit_identity"
            return record
        record["observed_commit"] = head
        record["tracked_clean"] = not git("status", "--porcelain", "--untracked-files=no")
        record["ok"] = head == expected and record["tracked_clean"]
    except (OSError, subprocess.SubprocessError) as error:
        record["error"] = type(error).__name__
    return record


def package_records(distributions=None):
    observed = {}
    for dist in metadata.distributions() if distributions is None else distributions:
        name = dist.metadata["Name"]
        if name:
            key = re.sub(r"[-_.]+", "-", name).lower()
            observed.setdefault(key, []).append(dist.version)
    required = {}
    for name in REQUIRED:
        versions = observed.get(name, [])
        expected = EXPECTED_VERSIONS.get(name)
        required[name] = {
            "present": bool(versions), "observed_versions": versions,
            "expected_version": expected,
            "ok": len(versions) == 1 and bool(versions[0])
                  and (expected is None or versions[0] == expected),
        }
    return {"required": required, "all_distribution_versions": dict(sorted(observed.items())),
            "ok": all(row["ok"] for row in required.values())}


def collect(paths=None):
    paths = {} if paths is None else paths
    repos = {name: checkout_record(paths.get(name, root), commit)
             for name, (root, commit) in CHECKOUTS.items()}
    packages = package_records()
    python_ok = sys.version_info >= (3, 11)
    return {
        "schema_version": 1, "kind": "v020-installed-image-metadata-inventory",
        "captured_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "native_run": False, "binary_compatibility": "not_tested",
        "scope": "Checkout HEADs, tracked cleanliness, and distribution metadata only; "
                 "no imported-module binding, image-digest, GPU, or binary validation.",
        "python": {"executable": sys.executable, "version": list(sys.version_info[:3]),
                   "minimum": [3, 11], "ok": python_ok},
        "checkouts": repos, "packages": packages,
        "inventory_checks_passed": python_ok and packages["ok"]
                                   and all(row["ok"] for row in repos.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, (root, _) in CHECKOUTS.items():
        parser.add_argument("--" + name, type=Path, default=Path(root))
    args = parser.parse_args()
    result = collect(vars(args))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["inventory_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
