#!/usr/bin/env python3
"""Offline transfer-only environment preparation for the pinned Miles image.

Run prepare with --base-python, --venv, --wheelhouse, --requirements,
--base-inventory, and --receipt. Run check with the same arguments afterward.
prepare requires an absent or empty venv directory and a nonexistent receipt; check requires the successful
prepare receipt and replaces it only after appending a check record. Neither
command downloads packages. Run the workload with VIRTUAL_ENV=<venv> and
PATH=<venv>/bin:$PATH, using <venv>/bin/python. The ray shim then uses that same
interpreter. Task source PYTHONPATH is the runner's responsibility.

Integrity checks cover package metadata, resolved module origins, and supplied
checkout HEAD/cleanliness. They do not hash every base file, enforce an OS-level
read-only mount, validate GPU binaries, or establish image-digest identity.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from email.parser import BytesParser
from zipfile import ZipFile
from urllib.parse import urlsplit, urlunsplit

OVERRIDES = {
    "datasets": "4.6.1", "dill": "0.4.0", "multiprocess": "0.70.18",
    "fsspec": "2026.2.0", "mcp": "1.30.0",
}
ROOTS = ("verifiers", "renderers", "openai-agents")
PROTECTED_MODULES = {
    "torch": "torch", "sglang": "sglang", "miles": "miles",
    "megatron-core": "megatron.core", "openai": "openai",
    "flashinfer-python": "flashinfer", "flash-attn": "flash_attn",
    "ray": "ray", "pyarrow": "pyarrow", "transformers": "transformers",
    "tensorboard": "tensorboard",
}
PROTECTED = set(PROTECTED_MODULES) | {
    "pip", "setuptools", "packaging", "triton", "torchvision", "torchaudio",
    "transformer-engine", "transformer-engine-cu13", "transformer-engine-torch",
    "flashinfer-cubin", "flashinfer-jit-cache",
}
ISOLATED_IMPORTS = ("verifiers.v1.env", "renderers", "agents", *OVERRIDES)
PTH_NAME = "_workshop_base_sites.pth"


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(value):
    return None if value is None else hashlib.sha256(value.encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def inside(path, directory):
    try:
        Path(path).resolve().relative_to(Path(directory).resolve())
        return True
    except ValueError:
        return False


def clean_env(venv=None, base_python=None):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("PIP_") or key.startswith("PYTHON") or key == "VIRTUAL_ENV":
            env.pop(key)
    env.update(PIP_CONFIG_FILE=os.devnull, PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", GIT_OPTIONAL_LOCKS="0")
    prefixes = []
    if venv:
        env["VIRTUAL_ENV"] = str(venv)
        env["TMPDIR"] = str(Path(venv) / ".tmp")
        prefixes.append(str(Path(venv) / "bin"))
    if base_python:
        prefixes.append(str(Path(base_python).parent))
    env["PATH"] = os.pathsep.join(prefixes + [env.get("PATH", os.defpath)])
    return env


def sanitized(value):
    def clean_url(match):
        parsed = urlsplit(match.group(0))
        return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))
    value = re.sub(r"https?://[^\s<>]+", clean_url, value)
    value = re.sub(r"(?i)(bearer\s+)[^\s,;]+", r"\1[REDACTED]", value)
    return re.sub(r"(?i)((?:api[_-]?key|access[_-]?token|password|secret|authorization)\s*[:=]\s*)[^\s,;]+",
                  r"\1[REDACTED]", value)


def run(command, env=None, payload=None, timeout=300, log_path=None):
    result = subprocess.run(command, input=None if payload is None else json.dumps(payload),
                            text=True, capture_output=True, env=env, timeout=timeout)
    if log_path:
        write_json(log_path, {"command": command, "returncode": result.returncode,
                              "stdout": sanitized(result.stdout), "stderr": sanitized(result.stderr)})
    require(result.returncode == 0,
            f"Subprocess failed ({result.returncode}): {command[0]} "
            f"{command[1:3]}; log={log_path}, stdout_sha256={text_hash(result.stdout)}, "
            f"stderr_sha256={text_hash(result.stderr)}")
    return result.stdout


def read_lock(path):
    result = {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s;]+)((?:\s+--hash=sha256:[a-f0-9]{64})+)", line)
        require(match is not None, f"Unsupported/unhashed lock line {number}")
        name, version, hashes = match.groups()
        name = canonical(name)
        require(name not in result, f"Duplicate lock name: {name}")
        require(name not in PROTECTED and not name.startswith("nvidia-"),
                f"Protected base package in lock: {name}")
        result[name] = {"version": version, "hashes": re.findall(r"sha256:([a-f0-9]{64})", hashes)}
    require(bool(result), "Empty requirements lock")
    for name, version in {**OVERRIDES, "verifiers": "0.2.0", "renderers": "0.1.10",
                          "openai-agents": "0.4.2"}.items():
        require(name in result and result[name]["version"] == version,
                f"Missing or incorrect required pin: {name}=={version}")
    return result


def module_origin(name):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    return {"origin": None if spec.origin is None else str(Path(spec.origin).resolve()),
            "search_locations": sorted(str(Path(p).resolve())
                                       for p in (spec.submodule_search_locations or []))}


def distribution_record(dist):
    return {"version": dist.version, "location": str(Path(dist.locate_file("")).resolve()),
            "metadata_path": str(Path(dist._path).resolve()),
            "metadata_sha256": text_hash(dist.read_text("METADATA")),
            "record_sha256": text_hash(dist.read_text("RECORD")),
            "direct_url_sha256": text_hash(dist.read_text("direct_url.json"))}


def uv_record():
    executable = shutil.which("uv")
    if executable is None:
        return {"present": False, "error": "uv executable not found on controlled PATH"}
    executable = str(Path(executable).absolute())
    value = {"present": True, "path": executable,
             "resolved_path": str(Path(executable).resolve()),
             "sha256": sha256_file(executable)}
    value["version"] = run([executable, "--version"], timeout=30).strip()
    require(value["version"].startswith("uv "), "Unexpected uv --version output")
    return value


def snapshot(names):
    import site
    import sysconfig
    all_distributions = {}
    for dist in md.distributions():
        name = canonical(dist.metadata["Name"])
        record = distribution_record(dist)
        if record not in all_distributions.setdefault(name, []):
            all_distributions[name].append(record)
    for records in all_distributions.values():
        records.sort(key=lambda item: (item["version"], item["metadata_path"]))
    active = {}
    for name in sorted(set(names) | PROTECTED):
        try:
            active[name] = distribution_record(md.distribution(name))
        except md.PackageNotFoundError:
            active[name] = None
    ray = md.distribution("ray")
    entries = [e for e in ray.entry_points if e.group == "console_scripts" and e.name == "ray"]
    require(len(entries) == 1, "Expected exactly one installed ray console entrypoint")
    return {
        "python": {"executable": sys.executable, "resolved_executable": str(Path(sys.executable).resolve()),
                   "version": list(sys.version_info[:3]), "prefix": sys.prefix,
                   "base_prefix": sys.base_prefix, "site_packages": site.getsitepackages(),
                   "purelib": sysconfig.get_path("purelib"), "platlib": sysconfig.get_path("platlib"),
                   "sys_path": sys.path},
        "all_distributions": dict(sorted(all_distributions.items())), "active": active,
        "modules": {name: module_origin(module) for name, module in PROTECTED_MODULES.items()},
        "ray_entrypoint": entries[0].value, "uv": uv_record(),
    }


def audit_wheels(wheelhouse, lock):
    from packaging.tags import sys_tags
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version
    compatible = set(sys_tags())
    selected = {name: [] for name in lock}
    files = sorted(Path(wheelhouse).glob("*.whl"))
    require(bool(files), "No wheels in wheelhouse")
    for path in files:
        name, version, _, tags = parse_wheel_filename(path.name)
        name = canonical(name)
        if name not in lock or version != Version(lock[name]["version"]):
            continue
        digest = sha256_file(path)
        require(digest in lock[name]["hashes"], f"Wheel hash mismatch: {path.name}")
        with ZipFile(path) as wheel:
            metadata_files = [p for p in wheel.namelist() if p.endswith(".dist-info/METADATA")]
            require(len(metadata_files) == 1, f"Ambiguous metadata in {path.name}")
            metadata = BytesParser().parsebytes(wheel.read(metadata_files[0]))
            require(canonical(metadata["Name"]) == name and Version(metadata["Version"]) == version,
                    f"Wheel filename/metadata mismatch: {path.name}")
        if compatible.intersection(tags):
            selected[name].append({"path": str(path.resolve()), "sha256": digest,
                                   "version": str(version)})
    for name, matches in selected.items():
        require(len(matches) == 1, f"Require exactly one compatible hashed wheel for {name}, got {len(matches)}")
    return {name: matches[0] for name, matches in selected.items()}


def dependency_closure():
    from packaging.markers import default_environment
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    environment = default_environment()
    pending = [(name, frozenset()) for name in ROOTS]
    wanted, visited, edges, errors, versions = {}, {}, {}, [], {}
    while pending:
        name, extras = pending.pop(0)
        name = canonicalize_name(name)
        wanted.setdefault(name, set()).update(extras)
        active_extras = frozenset(wanted[name])
        if visited.get(name) == active_extras:
            continue
        visited[name] = active_extras
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            errors.append(f"Missing distribution: {name}")
            continue
        versions[name] = distribution_record(dist)
        declared = {canonicalize_name(extra) for extra in dist.metadata.get_all("Provides-Extra", [])}
        for extra in active_extras - declared:
            errors.append(f"{name} does not declare requested extra {extra}")
        for raw in dist.requires or []:
            requirement = Requirement(raw)
            if requirement.marker and not any(requirement.marker.evaluate({**environment, "extra": extra})
                                               for extra in ("", *sorted(active_extras))):
                continue
            child = canonicalize_name(requirement.name)
            edge = {"from": name, "requirement": raw, "active_extras": sorted(active_extras)}
            try:
                child_dist = md.distribution(child)
                edge["observed_version"] = child_dist.version
                edge["ok"] = (requirement.url is None and
                              requirement.specifier.contains(child_dist.version, prereleases=True))
                if requirement.url:
                    errors.append(f"Cannot qualify direct-URL requirement for {name}: {child}")
                elif not edge["ok"]:
                    errors.append(f"{name}: {raw}; installed {child_dist.version}")
                pending.append((child, frozenset(canonicalize_name(e) for e in requirement.extras)))
            except md.PackageNotFoundError:
                edge.update(observed_version=None, ok=False)
                errors.append(f"{name}: missing {raw}")
            edges[(name, raw)] = edge
    return {"roots": list(ROOTS), "root_extras": [], "marker_environment": environment,
            "active_extras": {name: sorted(extras) for name, extras in sorted(wanted.items())},
            "distributions": versions, "requirements": list(edges.values()),
            "errors": sorted(set(errors)), "ok": not errors}


def import_checks():
    result = {}
    for name in ISOLATED_IMPORTS:
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                module = importlib.import_module(name)
            result[name] = {"ok": True, "origin": str(Path(module.__file__).resolve())}
        except Exception as exc:
            result[name] = {"ok": False, "error_type": type(exc).__name__,
                            "error": sanitized(str(exc))[:4000]}
        result[name].update(stdout_sha256=text_hash(out.getvalue()), stderr_sha256=text_hash(err.getvalue()))
    return result


def probe(payload):
    result = snapshot(payload["names"])
    if "wheelhouse" in payload:
        result["wheels"] = audit_wheels(payload["wheelhouse"], payload["lock"])
    if payload.get("validate"):
        result["dependency_closure"] = dependency_closure()
        result["imports"] = import_checks()
    return result


def call_probe(python, payload, env):
    result = json.loads(run([str(python), "-I", "-B", str(Path(__file__).resolve()), "_probe"],
                            payload=payload, env=env, timeout=600))
    require(result["ok"], f"Interpreter probe failed: {result.get('error_type')}: {result.get('error')}")
    return result["result"]


def checkout_snapshot(inventory, env):
    result = {}
    for name, record in inventory["checkouts"].items():
        path = record["path"]
        head = run(["git", "-C", path, "rev-parse", "HEAD"], env=env).strip()
        changed = run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"], env=env)
        result[name] = {"path": path, "head": head, "tracked_clean": not changed.strip()}
        require(head == record["observed_commit"] == record["expected_commit"], f"Checkout changed: {name}")
        require(result[name]["tracked_clean"] and record["tracked_clean"], f"Dirty checkout: {name}")
    return result


def compare_supplied(base, inventory):
    expected = {canonical(name): sorted(set(versions))
                for name, versions in inventory["packages"]["all_distribution_versions"].items()}
    observed = {name: sorted({record["version"] for record in records})
                for name, records in base["all_distributions"].items()}
    differences = {name: {"supplied": expected.get(name), "observed": observed.get(name)}
                   for name in sorted(set(expected) | set(observed)) if expected.get(name) != observed.get(name)}
    require(not differences, "Base inventory mismatch: " + json.dumps(differences, sort_keys=True))
    require(base["python"]["version"] == inventory["python"]["version"], "Base Python version differs from inventory")
    require(base["python"]["executable"] == inventory["python"]["executable"], "Base Python path differs from inventory")
    require(inventory["inventory_checks_passed"] and inventory["packages"]["ok"], "Supplied inventory did not pass")
    for name in PROTECTED_MODULES:
        require(base["active"][name] is not None and base["modules"][name] is not None,
                f"Protected base package/module unavailable: {name}")
    require(base["uv"]["present"], "uv executable absent from base PATH")


def validate_isolated(isolated, base, lock, venv):
    errors = []
    if Path(isolated["python"]["prefix"]).resolve() != venv.resolve():
        errors.append("Isolated interpreter prefix does not match requested venv")
    pip = isolated["active"]["pip"]
    if pip is None or not inside(pip["metadata_path"], venv):
        errors.append("Bootstrap pip is not owned by the isolated environment")
    for name, pin in lock.items():
        active = isolated["active"][name]
        if active is None or active["version"] != pin["version"] or not inside(active["metadata_path"], venv):
            errors.append(f"Locked package is not active from isolated environment: {name}")
    for name in PROTECTED - {"pip"}:
        if isolated["active"][name] != base["active"][name]:
            errors.append(f"Protected package provenance changed: {name}")
    for name in PROTECTED_MODULES:
        if isolated["modules"][name] != base["modules"][name]:
            errors.append(f"Protected module binding changed: {name}")
    if isolated["uv"] != base["uv"]:
        errors.append("uv executable/version/hash differs from base")
    if isolated["ray_entrypoint"] != base["ray_entrypoint"]:
        errors.append("ray entrypoint differs from base")
    for name, entry in isolated["imports"].items():
        if not entry["ok"] or not inside(entry.get("origin", "/"), venv):
            errors.append(f"Import did not resolve successfully inside isolated environment: {name}")
    errors.extend(isolated["dependency_closure"]["errors"])
    return errors


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build(args):
    venv, receipt_path = Path(args.venv).absolute(), Path(args.receipt).absolute()
    require(venv == venv.resolve() and receipt_path == receipt_path.resolve(), "Use real paths without symlink parents")
    require(args.command != "prepare" or not venv.exists() or (venv.is_dir() and not any(venv.iterdir())),
            "prepare requires an absent or empty real venv directory")
    require(args.command != "prepare" or not receipt_path.exists(), "prepare will not overwrite an existing receipt")
    inventory = json.loads(Path(args.base_inventory).read_text())
    lock = read_lock(args.requirements)
    base_env = clean_env(base_python=args.base_python)
    payload = {"names": list(lock)}
    base = call_probe(args.base_python, payload, base_env)
    compare_supplied(base, inventory)
    protected_paths = [base["python"]["prefix"], *base["python"]["site_packages"],
                       *(entry["path"] for entry in inventory["checkouts"].values())]
    for protected in protected_paths:
        require(not inside(venv, protected) and not inside(protected, venv),
                f"Venv overlaps base path: {protected}")
        require(not inside(receipt_path, protected), f"Receipt would write under base path: {protected}")
    require(not inside(receipt_path, venv), "Receipt must be outside the venv")
    checkouts = checkout_snapshot(inventory, base_env)
    for name, pin in lock.items():
        existing = base["all_distributions"].get(name, [])
        require(not existing or name in OVERRIDES,
                f"Unapproved base shadowing by lock: {name}")
    wheel_probe = call_probe(args.base_python,
                            {**payload, "wheelhouse": args.wheelhouse, "lock": lock}, base_env)
    wheels = wheel_probe.pop("wheels")
    require(wheel_probe == base, "Base changed during preflight")
    inputs = {"requirements_path": str(Path(args.requirements).resolve()),
              "requirements_sha256": sha256_file(args.requirements),
              "base_inventory_path": str(Path(args.base_inventory).resolve()),
              "base_inventory_sha256": sha256_file(args.base_inventory),
              "helper_sha256": sha256_file(__file__), "wheels": wheels}
    receipt = {"schema_version": 1, "kind": "workshop-transfer-isolated-environment",
               "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
               "venv": str(venv), "inputs": inputs, "base_before": base,
               "base_checkouts_before": checkouts, "commands": [], "checks": [],
               "scope": __doc__}
    if args.command == "check":
        receipt = json.loads(receipt_path.read_text())
        require(receipt["status"] == "ready", "check requires a successful prepare receipt")
        require(receipt["inputs"] == inputs and receipt["venv"] == str(venv), "Inputs differ from preparation receipt")
        require(receipt["base_before"] == base, "Base differs from preparation snapshot")
    else:
        write_json(receipt_path, receipt)
    failure = None
    try:
        if args.command == "prepare":
            command = [args.base_python, "-I", "-B", "-m", "venv", "--system-site-packages", str(venv)]
            receipt["commands"].append(command)
            run(command, env=base_env)
            (venv / ".tmp").mkdir()
            isolated_python = venv / "bin/python"
            isolated_env = clean_env(venv, args.base_python)
            paths = json.loads(run([str(isolated_python), "-I", "-B", "-c",
                                   "import json,sysconfig; print(json.dumps({k:sysconfig.get_path(k) for k in ('purelib','platlib')}))"],
                                  env=isolated_env))
            inherit = list(dict.fromkeys(base["python"]["site_packages"]))
            pth = "import site; [site.addsitedir(p) for p in " + repr(inherit) + "]\n"
            for site_path in set(paths.values()):
                require(inside(site_path, venv), "Venv site path escaped isolated prefix")
                Path(site_path, PTH_NAME).write_text(pth)
            receipt["inheritance"] = {"base_site_packages": inherit, "pth": pth,
                                      "pth_paths": [str(Path(p, PTH_NAME)) for p in sorted(set(paths.values()))]}
            private_wheels = venv / ".wheelhouse"
            private_wheels.mkdir()
            for record in wheels.values():
                source = Path(record["path"])
                target = private_wheels / source.name
                shutil.copyfile(source, target)
                require(sha256_file(target) == record["sha256"], f"Staged wheel hash mismatch: {source.name}")
            private_lock = venv / "requirements.lock"
            shutil.copyfile(args.requirements, private_lock)
            require(sha256_file(private_lock) == inputs["requirements_sha256"], "Lock changed during staging")
            command = [str(isolated_python), "-I", "-B", "-m", "pip", "--isolated",
                       "--disable-pip-version-check", "--require-virtualenv", "install", "--no-index",
                       "--no-deps", "--require-hashes", "--ignore-installed", "--no-cache-dir", "--no-compile",
                       "--only-binary=:all:", "--find-links", str(private_wheels), "-r", str(private_lock),
                       "--report", str(venv / "pip-install-report.json")]
            receipt["commands"].append(command)
            install_log = venv / "pip-install-log.json"
            receipt["install_log"] = str(install_log)
            run(command, env=isolated_env, timeout=600, log_path=install_log)
            shim = ("#!" + str(isolated_python) + "\nimport sys\nsys.dont_write_bytecode = True\nfrom importlib.metadata import distribution\n"
                    "entries = [e for e in distribution('ray').entry_points if e.group == 'console_scripts' and e.name == 'ray']\n"
                    "assert len(entries) == 1 and entries[0].value == " + repr(base["ray_entrypoint"]) + "\n"
                    "sys.exit(entries[0].load()())\n")
            ray_path = venv / "bin/ray"
            require(not ray_path.exists(), "ray shim destination unexpectedly exists")
            ray_path.write_text(shim)
            ray_path.chmod(0o755)
            receipt["ray_shim"] = {"path": str(ray_path), "sha256": sha256_file(ray_path),
                                   "entrypoint": base["ray_entrypoint"], "interpreter": str(isolated_python)}
        isolated_python, isolated_env = venv / "bin/python", clean_env(venv, args.base_python)
        for path in receipt["inheritance"]["pth_paths"]:
            require(Path(path).read_text() == receipt["inheritance"]["pth"], "Inheritance .pth changed")
        require(sha256_file(receipt["ray_shim"]["path"]) == receipt["ray_shim"]["sha256"], "ray shim changed")
        isolated = call_probe(isolated_python, {**payload, "validate": True}, isolated_env)
        errors = validate_isolated(isolated, base, lock, venv)
        receipt["isolated"] = isolated
        receipt["checks"].append({"at": datetime.now(timezone.utc).isoformat(), "command": args.command,
                                   "errors": errors})
        receipt["ray_check_log"] = str(venv / "ray-check-log.json")
        ray_result = run([str(venv / "bin/ray"), "--version"], env=isolated_env, timeout=120,
                         log_path=receipt["ray_check_log"]).strip()
        receipt["checks"][-1]["ray_version"] = ray_result
        require(not errors, "Isolation/dependency validation failed; see receipt checks and isolated snapshot")
        receipt["status"] = "ready"
    except Exception as exc:
        failure = exc
        receipt["status"] = "failed"
        receipt["error"] = {"type": type(exc).__name__, "message": sanitized(str(exc))}
    finally:
        try:
            after = call_probe(args.base_python, payload, base_env)
            compare_supplied(after, inventory)
            after_checkouts = checkout_snapshot(inventory, base_env)
            receipt["base_after"] = after
            receipt["base_checkouts_after"] = after_checkouts
            receipt["base_unchanged"] = after == base and after_checkouts == checkouts
            require(receipt["base_unchanged"], "Base metadata/origins/checkouts changed")
        except Exception as exc:
            receipt["status"] = "failed"
            receipt["base_unchanged"] = False
            receipt["base_check_error"] = {"type": type(exc).__name__, "message": sanitized(str(exc))}
            failure = failure or exc
        receipt["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(receipt_path, receipt)
    if failure:
        raise failure
    print(json.dumps({"status": receipt["status"], "receipt": str(receipt_path),
                      "python": str(venv / "bin/python"), "ray": str(venv / "bin/ray"),
                      "base_unchanged": receipt["base_unchanged"]}))


def main():
    if sys.argv[1:] == ["_probe"]:
        try:
            output = {"ok": True, "result": probe(json.load(sys.stdin))}
        except Exception as exc:
            output = {"ok": False, "error_type": type(exc).__name__, "error": sanitized(str(exc))}
        print(json.dumps(output, sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("prepare", "check"))
    for flag in ("base-python", "venv", "wheelhouse", "requirements", "base-inventory", "receipt"):
        parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    try:
        build(args)
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
