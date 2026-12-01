"""Notebook orchestration for named, verifiable Miles workshop runs."""

from dataclasses import dataclass
import functools
import hashlib
import html
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

from tools import learner_diagnostics, module_support, runtime_identity, workshop_cli
from tools.runtime_profile import read_profile

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = {"core": "run", "agent": "agent", "systems": "systems"}
KINDS = {
    "core": "core-cli-session",
    "agent": "connector-cli-session",
    "systems": "systems-cli-session",
}
FINISHED = {
    "core": "core_evidence_validated",
    "agent": "connector_evidence_validated",
    "systems": "recorded_evidence_validated",
}


def read(path):
    return json.loads(Path(path).read_bytes())


@dataclass
class Run:
    stage: str
    name: str
    checked: dict
    receipt: dict
    session_dir: Path

    @property
    def directory(self):
        result = Path(self.receipt["child"]["output"]).resolve()
        if not result.is_relative_to((ROOT / "artifacts").resolve()):
            raise ValueError("Unexpected job directory")
        return result

    @property
    def command(self):
        return read(self.directory / "run.json")["command"]

    @functools.cached_property
    def summary(self):
        return read(self.directory / "summary.json")

    @functools.cached_property
    def diagnostics(self):
        return learner_diagnostics.analyze_core_run(
            self.directory, session_receipt=self.session_dir / "session.json"
        )


class Progress:
    """Read complete metric records incrementally, including partial writes."""

    def __init__(self):
        self.offsets = {}
        self.rollout = 0
        self.reward = None

    def update(self, event_directory):
        for path in sorted(event_directory.glob("*.jsonl")):
            with path.open("rb") as stream:
                stream.seek(self.offsets.get(path, 0))
                while True:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    self.offsets[path] = stream.tell()
                    event = json.loads(line)
                    metrics = event.get("metrics", {})
                    if (
                        "rollout/step" in metrics
                        and "rollout/raw_reward_filtered" in metrics
                    ):
                        step = int(metrics["rollout/step"]) + 1
                        if step >= self.rollout:
                            self.rollout, self.reward = (
                                step,
                                metrics["rollout/raw_reward_filtered"],
                            )


def last_lines(path, count=20):
    with Path(path).open("rb") as stream:
        stream.seek(max(0, Path(path).stat().st_size - 65536))
        return "\n".join(stream.read().decode(errors="replace").splitlines()[-count:])


def show_command(argv, focus):
    """Highlight selected options while retaining a copyable native command."""
    from IPython.display import HTML, display

    plain = shlex.join(argv)
    key = set(focus)
    marked = " ".join(
        (
            ("<mark>" + html.escape(shlex.quote(arg)) + "</mark>")
            if arg in key
            else html.escape(shlex.quote(arg))
        )
        for arg in argv
    )
    display(
        HTML(
            "<details><summary>Full Miles command and selected flags</summary><pre style='white-space:pre-wrap'>"
            + marked
            + "</pre></details>"
        )
    )
    return plain


class Lesson:
    def __init__(self, ident):
        self.ident = ident
        self.catalog, _ = module_support.verify_payload()
        self.spec = self.catalog["modules"][ident]
        self.profile = read_profile()
        if self.profile["gpus"] != 1:
            raise ValueError("Select the single-GPU workshop profile")
        self.identity = runtime_identity.current_identity()
        prefix = os.environ.get("WORKSHOP_INSPECTION_PREFIX", self.spec["prefix"])
        self.names = {stage: prefix + "-" + stage for stage in self.spec["stages"]}
        self.reuse = (
            os.environ.get("WORKSHOP_MODULE_CORE_SESSION") if ident == "03" else None
        )
        if self.reuse:
            self.names["core"] = self.reuse
        for name in self.names.values():
            workshop_cli.session_path(name)
        inspection = os.environ.get("WORKSHOP_INSPECTION_ID") or uuid.uuid4().hex
        workshop_cli.session_path(inspection)
        self.output = ROOT / "artifacts/inspections" / inspection
        self.output.mkdir(parents=True, exist_ok=False)
        self.inspected, self.views = {}, {}
        self.runs = {}

    def config(self, stage):
        if stage not in self.names:
            raise ValueError("Stage does not belong to this module")
        return ROOT / "configs" / (stage + "-1gpu.json")

    def _load(self, stage, name, config, *, explicit=False):
        directory = workshop_cli.session_path(name)
        path = directory / "session.json"
        before = path.read_bytes()
        receipt = json.loads(before)
        if (
            receipt["kind"] != KINDS[stage]
            or receipt["name"] != name
            or not runtime_identity.matches(receipt, self.identity)
        ):
            raise ValueError("Session stage, name, or runtime differs: " + name)
        if receipt["config"]["gpus"] != self.profile["gpus"]:
            raise ValueError("Session uses a different GPU profile")
        if not explicit:
            workshop_cli.check_requested_inputs(stage, config, receipt, directory)
        checked = workshop_cli.inspect(name)
        if path.read_bytes() != before:
            raise ValueError("Session changed during inspection")
        self.inspected[stage] = {
            "name": name,
            "path": str(path),
            "sha256": hashlib.sha256(before).hexdigest(),
        }
        self.names[stage] = name
        run = Run(stage, name, checked, receipt, directory)
        self.runs[stage] = run
        return run

    def run(self, stage, *, config=None, name=None, reuse_session=None):
        """Reuse a verified result or wait for a background CLI with one display line."""
        from IPython.display import display

        if reuse_session is not None:
            if self.ident != "03" or stage != "core" or config or name:
                raise ValueError(
                    "A named external core run is supported only in module 03"
                )
            self.reuse = reuse_session
            self.names["core"] = reuse_session
        default = self.config(stage)
        config = Path(config or default).resolve()
        name = name or self.names[stage]
        session = workshop_cli.session_path(name) / "session.json"
        if self.reuse and stage == "core":
            with workshop_cli.session_lock(name, shared=True):
                return self._load(stage, name, config, explicit=True)
        if session.is_file() and read(session)["status"] == FINISHED[stage]:
            with workshop_cli.session_lock(name, shared=True):
                if session.is_file() and read(session)["status"] == FINISHED[stage]:
                    result = self._load(stage, name, config)
                    print("Using completed run", name)
                    return result
        logdir = ROOT / "artifacts/notebook-logs"
        logdir.mkdir(parents=True, exist_ok=True)
        log = logdir / (name + "-" + uuid.uuid4().hex[:10] + ".log")
        argv = [
            sys.executable,
            str(ROOT / "tools/workshop_cli.py"),
            ACTIONS[stage],
            "--config",
            str(config),
            "--session",
            name,
            "--if-needed",
        ]
        print("Job log in Terminal: tail -f " + shlex.quote(str(log)))
        native_log = None
        started = time.monotonic()
        total = {"core": 60, "agent": 3, "systems": 0}[stage]
        stats = Progress()
        handle = display("Starting " + name, display_id=True)
        marker = None
        try:
            with log.open("x") as sink:
                job = subprocess.Popen(
                    argv,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    while job.poll() is None:
                        if session.is_file():
                            receipt = read(session)
                            child = receipt.get("child")
                            if child and child.get("output"):
                                if receipt.get("session_id") != marker:
                                    stats = Progress()
                                    marker = receipt.get("session_id")
                                    native_log = Path(child["output"]) / "train.log"
                                    print(
                                        "Miles log in Terminal: tail -f --retry "
                                        + shlex.quote(str(native_log))
                                    )
                                stats.update(Path(child["output"]) / "events")
                        reward = (
                            "waiting"
                            if stats.reward is None
                            else format(stats.reward, ".3f")
                        )
                        message = (
                            f"{name} | rollout {stats.rollout}/{total} | reward {reward}"
                            if total
                            else name + " | loading recorded schedules"
                        )
                        if handle:
                            handle.update(
                                f"{message} | {time.monotonic()-started:.0f}s"
                            )
                        time.sleep(2)
                except BaseException:
                    if job.poll() is None:
                        job.send_signal(signal.SIGINT)
                        job.wait(timeout=150)
                    raise
            if job.returncode:
                excerpt = last_lines(log, 20)
                if native_log and native_log.is_file():
                    excerpt = last_lines(native_log, 14) + "\n" + last_lines(log, 6)
                raise RuntimeError(
                    f"{name} failed (exit {job.returncode}). Log: {log}\n" + excerpt
                )
            with workshop_cli.session_lock(name, shared=True):
                result = self._load(stage, name, config)
        except BaseException:
            if handle:
                handle.update(name + " | stopped")
            raise
        if handle:
            if total and "child" in result.receipt:
                stats.update(result.directory / "events")
            reward = (
                f"{stats.reward:.3f}" if stats.reward is not None else "unavailable"
            )
            final = (
                f"rollout {stats.rollout}/{total} | reward {reward}"
                if total
                else "recorded comparison"
            )
            handle.update(
                f"{name} | {final} | finished in {time.monotonic()-started:.0f}s"
            )
        return result

    def diagnostic(self, run, section):
        name = {
            "health": "reward-health",
            "uncertainty": "uncertainty",
            "agreement": "agreement",
        }[section]
        self.views[name] = learner_diagnostics.notebook_view(
            run.diagnostics, self.output / name, section=section
        )

    def finish(self, *, card_path=None, source_contract=None):
        values = {
            "MODULE_ID": self.ident,
            "MODULE_KERNEL_PID": os.getpid(),
            "ROOT": ROOT,
            "INSPECTED_SESSIONS": self.inspected,
            "LEARNER_VIEWS": self.views,
            "SESSION_NAMES": self.names,
            "RUNTIME_IDENTITY": self.identity,
            "INSPECTION_DIR": self.output,
            "read_profile": read_profile,
            "GPU_PROFILE": self.profile,
            "EXPLICIT_CORE_REUSE": self.reuse,
        }
        if self.ident == "03":
            values.update(
                systems_checked=self.runs["systems"].checked,
                native_demo={"mode": "recorded"},
            )
        if card_path is not None:
            values.update(card_path=card_path, experiment_contract=source_contract)
        return module_support.finish(self.ident, values)


def learning_curve(summary, kind):
    """Separate the changing training population from a fixed evaluation comparison."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    if kind == "training":
        rewards = summary["retained_training_rewards"]
        ax.plot(range(1, len(rewards) + 1), rewards)
        ax.set(
            xlabel="Rollout",
            ylabel="Mean retained reward",
            title="Reward on each training batch",
            ylim=(0, 1),
        )
    elif kind == "heldout":
        counts = [summary["eval_correct_before"], summary["eval_correct_after"]]
        n = summary["eval_population"]
        bars = ax.bar(
            ["Before", "After"], [x / n for x in counts], color=["#687780", "#197354"]
        )
        ax.bar_label(bars, labels=[f"{x}/{n}" for x in counts])
        ax.set(
            ylabel="Fraction correct",
            title="Same held-out questions, before and after",
            ylim=(0, 1),
        )
    else:
        raise ValueError(kind)
    from io import BytesIO
    from IPython.display import Image, display

    image = BytesIO()
    fig.savefig(image, format="png", dpi=130)
    display(Image(data=image.getvalue()))
    plt.close(fig)


def agent_trajectory(run):
    """Decode a saved correct tool cycle using the tokenizer that produced it."""
    from tools.connector_helpers import show_connector_trace

    results = read(run.directory / "connector-summary.json")
    return (
        show_connector_trace(results, run.directory, results["model_profile"]),
        results,
    )


def bottleneck(lesson, core):
    """Bind timing and memory observations to the selected core run."""
    from tools import bottleneck_view

    report = bottleneck_view.build_view(
        core.directory,
        evidence_mode="current-session",
        expected_child_run_id=core.receipt["child"]["child_run_id"],
    )
    view = bottleneck_view.notebook_view(
        report, lesson.output / "bottleneck", identify_devices=False
    )
    lesson.views["bottleneck"] = view
    return view
