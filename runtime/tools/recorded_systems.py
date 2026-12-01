"""Present the measured two-GPU comparison on a one-GPU workshop seat."""
import json
from pathlib import Path

from tools import runtime_identity, session_archive
from tools.workshop_cli import ROOT, save, session_path

def measurements():
    return json.loads((ROOT / "reference/schedules.json").read_text())

def run(config_path, name):
    config = json.loads(Path(config_path).read_text())
    if config["gpus"] != 1:
        raise ValueError("This recorded comparison uses the one-GPU learner profile")
    directory = session_path(name)
    with session_archive.launch_guard(ROOT, name):
        directory.mkdir(parents=True, exist_ok=False)
        save(directory / "comparison.json", measurements())
        save(directory / "session.json", {
            "kind": "systems-cli-session", "status": "recorded_evidence_validated",
            "name": name, "config": config, **runtime_identity.fields(),
        })
    print(json.dumps(inspect(name), indent=2))

def inspect(name):
    directory = session_path(name)
    record = json.loads((directory / "session.json").read_text())
    data = json.loads((directory / "comparison.json").read_text())
    if (record["kind"] != "systems-cli-session" or record["name"] != name
            or not runtime_identity.matches(record, runtime_identity.current_identity())
            or data != measurements()):
        raise ValueError("Saved comparison differs from this course")
    return {"status": record["status"], "mode": "recorded", "output": None, **data}

