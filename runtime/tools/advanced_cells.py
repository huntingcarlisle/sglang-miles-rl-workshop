"""Source-based model triage and a proposed experiment card; no model execution."""
import json
from pathlib import Path
import subprocess

AUDITED_MILES = "8e419cc739fb09b5f21085aeacc7f6fd951084e1"
SOURCE_FILES = (
    "miles/backends/fsdp_utils/adaptations/arch_adapter.py",
    "miles/backends/fsdp_utils/adaptations/specs/__init__.py",
    "miles/backends/fsdp_utils/adaptations/specs/qwen3.py",
    "miles/backends/fsdp_utils/adaptations/specs/qwen3_moe.py",
    "miles/backends/fsdp_utils/adaptations/config_checks.py",
    "miles/backends/fsdp_utils/adaptations/routing_replay.py",
    "miles/backends/training_utils/replay/data.py",
    "miles/utils/replay_base.py",
    "miles/utils/types.py",
    "docs/user-guide/customization.md",
    "docs/advanced/on-policy-distillation.md",
    "miles/rollout/on_policy_distillation.py",
    "examples/experimental/verifiers/verifiers_rollout.py",
    "examples/on_policy_distillation/run-qwen3-8B-opd.sh",
)


def verified_sources(workshop_root=Path("/dli/task"), miles_root=Path("/root/miles")):
    """Read the installed release without importing model, Torch or CUDA modules."""
    workshop_root, miles_root = Path(workshop_root), Path(miles_root)
    lock = json.loads((workshop_root / "ops/versions.json").read_text())
    expected = lock["miles"]["commit"]
    if expected != AUDITED_MILES:
        raise ValueError("The Miles lock changed; review these source exercises before using them")
    actual = subprocess.check_output(["git", "-C", str(miles_root), "rev-parse", "HEAD"], text=True, timeout=10).strip()
    if actual != expected:
        raise ValueError("Installed Miles does not match the workshop lock")
    sources = {}
    for relative in SOURCE_FILES:
        raw = (miles_root / relative).read_bytes()
        committed = subprocess.check_output(["git", "-C", str(miles_root), "show", expected + ":" + relative], timeout=10)
        if raw != committed:
            raise ValueError("Installed source differs from its pinned revision: " + relative)
        sources[relative] = raw.decode()
    return {"commit": expected, "sources": sources, "lock": lock,
            "workshop_root": workshop_root, "miles_root": miles_root}


def source_excerpt(context, relative, marker, lines=6):
    source = context["sources"][relative].splitlines()
    start = next((i for i, line in enumerate(source) if marker in line), None)
    if start is None:
        raise ValueError("Source marker changed: " + relative + " / " + marker)
    return str(context["miles_root"] / relative) + "\n" + "\n".join(
        f"{i + 1}: {source[i]}" for i in range(start, min(start + lines, len(source))))


def experiment_context(context, control_run=None):
    lock = context["lock"]
    model = next(item for item in lock["assets"] if item["name"] == "model")
    dataset = next(item for item in lock["assets"] if item["name"] == "dataset")
    receipt_path = Path(control_run) / "run.json" if control_run is not None else None
    receipt = json.loads(receipt_path.read_text()) if receipt_path is not None and receipt_path.is_file() else None
    if receipt is not None and (receipt["model_profile"] != "core" or receipt["miles_commit"] != context["commit"]):
        raise ValueError("Use the earlier core run receipt at this Miles revision as the workshop reference")
    return {
        "status": "Proposed model experiment",
        "workshop_reference": {"model": model["repo_id"], "model_revision": model["revision"],
                               "dataset": dataset["repo_id"], "dataset_revision": dataset["revision"],
                               "miles_commit": context["commit"], "sglang_commit": lock["sglang"]["commit"],
                               "run_receipt": str(receipt_path) if receipt is not None else "UNKNOWN: retain the earlier run receipt",
                               "image_id": receipt["image_id"] if receipt is not None else "UNKNOWN: read the measured control receipt",
                               "use": "H100 method reference; not a performance comparison control for a new workload"},
        "target_model": "HYPOTHETICAL example_dense / ExampleDenseForCausalLM; HF and SGLang registration stipulated; model/checkpoint revision UNKNOWN",
        "training_backend": "FSDP generic HF path proposed, unverified; review ArchAdapter hooks and config_checks before a run. Megatron would need its own model-provider/checkpoint review.",
        "tokenizer_and_template": "Hypothetical registered tokenizer; revision, special-token IDs and HF/SGLang template equivalence UNKNOWN",
        "weight_mapping": "ArchAdapter.param_transform is the FSDP rewrite hook; default identity mapping is not a tensor-equality test. Names/shapes/dtypes and receiver correspondence UNKNOWN.",
        "hardware": "Target hardware: exact GPU/CPU SKU, count, topology, memory, driver and container UNKNOWN",
        "parallelism": "Proposed initial TP=1, DP=1, dense EP not applicable; fit is unverified. Keep layout fixed in the comparison.",
        "kernels_and_precision": "Hold BF16 fixed; target attention/collective kernels and driver compatibility UNKNOWN. H100 kernel success does not verify the target.",
        "transport": "Hold one release-supported FSDP transport fixed and retain its actual command/event evidence; target selection UNKNOWN",
        "numerical_contract": "Check actor/rollout logprobs on identical token IDs before timing. Tolerance UNKNOWN: predeclare it. Dense target has no MoE routes; a later MoE target needs an adapter and routing coverage.",
        "comparison_control": "After correctness bring-up, same target model revision, target host, task IDs, seeds, GRPO settings and precision; training response cap 1024, evaluation cap 1024",
        "task_and_quality_population": "Use the fixed disjoint GSM8K train/test IDs and boxed-answer grader; re-render with the target tokenizer. Record failures and truncations in the denominator.",
        "metrics": "Startup, generation, training, logprob, refit and environment wait; total step time; per-stage tokens/s/GPU at fixed precision; sampled memory; fixed held-out numerator/denominator; truncation and numerical mismatch",
        "source_map": {"adapter": "miles/backends/fsdp_utils/adaptations/specs/__init__.py",
                       "weight_mapping": "miles/backends/fsdp_utils/adaptations/arch_adapter.py",
                       "rollout_reward_hooks": "docs/user-guide/customization.md"},
    }
