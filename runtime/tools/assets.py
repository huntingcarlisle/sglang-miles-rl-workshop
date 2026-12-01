#!/usr/bin/env python3
"""Download immutable public snapshots at image-build time; verify offline at launch.

This does not prepare tasks, train models, or prove that a cache is semantically
correct. The manifest detects subsequent missing/changed bytes in the selected
files. Repository revisions identify their original source.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import urllib.parse
import urllib.request


DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "ops" / "versions.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_files(lock):
    if lock["schema_version"] != 1:
        raise ValueError("unsupported asset lock schema")
    entries = {}
    for asset in lock["assets"]:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", asset["name"]):
            raise ValueError("invalid asset name")
        if not re.fullmatch(r"[0-9a-f]{40}", asset["revision"]):
            raise ValueError("asset revision must be an immutable commit")
        if asset["repo_type"] not in ("model", "dataset"):
            raise ValueError("unsupported repository type")
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", asset["repo_id"]):
            raise ValueError("invalid repository ID")
        if not asset["files"]:
            raise ValueError("empty asset file list")
        for filename in asset["files"]:
            relative = PurePosixPath(filename)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("unsafe asset path")
            key = str(PurePosixPath(asset["name"]) / relative)
            if key in entries:
                raise ValueError("duplicate asset path")
            prefix = "datasets/" if asset["repo_type"] == "dataset" else ""
            url = "https://huggingface.co/" + prefix + asset["repo_id"]
            url += "/resolve/" + asset["revision"] + "/" + urllib.parse.quote(str(relative))
            entries[key] = url
    if not entries:
        raise ValueError("no assets selected")
    return entries


def cache_path(root, name):
    path = root / name
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("cache path escapes asset root")
    return path


def lock_digest(lock):
    asset_selection = {"schema_version": lock["schema_version"], "assets": lock["assets"]}
    return hashlib.sha256(json.dumps(asset_selection, sort_keys=True).encode()).hexdigest()


def download(lock, root):
    entries = selected_files(lock)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        verify(lock, root)
        return
    manifest = {"schema_version": 1, "lock_sha256": lock_digest(lock), "files": {}}
    for name, url in entries.items():
        target = cache_path(root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = cache_path(root, name + ".partial")
        print("Fetching", name, flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        if partial.stat().st_size == 0:
            raise ValueError("downloaded an empty asset: " + name)
        partial.replace(target)
        manifest["files"][name] = {
            "bytes": target.stat().st_size,
            "sha256": sha256(target),
            "source": url,
        }
    temporary = root / "manifest.json.partial"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(manifest_path)
    verify(lock, root)


def verify(lock, root):
    entries = selected_files(lock)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema_version"] != 1 or manifest["lock_sha256"] != lock_digest(lock):
        raise ValueError("cache was built against a different lock")
    if set(manifest["files"]) != set(entries):
        raise ValueError("cache manifest does not cover the exact selected files")
    total_bytes = 0
    for name, url in entries.items():
        record = manifest["files"][name]
        target = cache_path(root, name)
        if record["source"] != url:
            raise ValueError("asset provenance mismatch: " + name)
        if record["bytes"] <= 0 or target.stat().st_size != record["bytes"]:
            raise ValueError("asset size mismatch: " + name)
        if sha256(target) != record["sha256"]:
            raise ValueError("asset checksum mismatch: " + name)
        total_bytes += record["bytes"]
    return {"files_verified": len(entries), "bytes_verified": total_bytes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    if args.action == "download":
        download(lock, args.root)
    print(json.dumps(verify(lock, args.root), sort_keys=True))


if __name__ == "__main__":
    main()
