"""Validate captured coding outputs against the active environment and model."""
import datetime as dt
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import uuid

MILES = "8e419cc739fb09b5f21085aeacc7f6fd951084e1"

SOURCES = {"miles": MILES, "sglang": "fd017154ad278e753c47ee376de611561e2455ea", "megatron": "809217f40d60ea671aa9958fcdbc754b33758e42"}

SCALING_MODEL = ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e")

CONNECTOR_MODEL = ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")

CONNECTOR_PROFILE = "connector"

REQUIRED_ENV_FILES = {"run_rl.py", "inspect_run.py", "regrade.py", "workshop_code_task.py",
                      "vendor-manifest.json", "harness-uv.lock", "tool-env.toml", "transfer-env.toml",
                      "vendor/code_golf_v1/code_golf_v1/taskset.py"}

from tools import runtime_identity as provenance

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()

def read(path):
    def pairs(items):
        result={}
        for key,value in items:
            require(key not in result,"Duplicate JSON key in "+str(path)+": "+key)
            result[key]=value
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON constant: "+value)
    return json.loads(Path(path).read_text(),object_pairs_hook=pairs,parse_constant=invalid)

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

def stamp(value):
    value=re.sub(r"(\.\d{6})\d+(?=[+-])",r"\1",value.replace("Z","+00:00"))
    result=dt.datetime.fromisoformat(value)
    require(result.tzinfo is not None,"Timestamp lacks timezone")
    return result

def within(receipt, notebook):
    start,end=stamp(receipt["started_at"]),stamp(receipt["finished_at"])
    require(stamp(notebook["started_at"]) <= start <= stamp(receipt["training_process_finished_at"]) <= end <= stamp(notebook["finished_at"]),
            "Run was not completed within this notebook execution")
    require(finite(receipt["elapsed_seconds"]) and receipt["elapsed_seconds"]>0,"Missing run duration")

def flag(argv,name):
    require(argv.count(name)==1,"Missing/repeated argument "+name)
    return argv[argv.index(name)+1]

def safe(root,relative):
    p=Path(relative)
    require(not p.is_absolute() and ".." not in p.parts,"Unsafe manifest/artifact path")
    result=Path(root)/p
    require(result.resolve().is_relative_to(Path(root).resolve()),"Path escapes its root")
    return result

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def run_contract(run,image,gpus,notebook):
    receipt=read(run/"run.json")
    require(provenance.matches(receipt,image) and receipt["exit_code"]==0 and not receipt["cleanup_errors"] and "error" not in receipt,"Run image/exit/cleanup mismatch")
    require(uuid.UUID(receipt["child_run_id"]).hex==receipt["child_run_id"],"Invalid retained child UUID")
    hardware=receipt["hardware"]
    require(hardware["gpu_count"]==gpus and len({x["uuid"] for x in hardware["gpu_inventory"]})==gpus,"Run GPU population mismatch")
    require(hardware["source_commits"]==SOURCES,"Released source lock mismatch")
    require(flag(receipt["command"],"--num-gpus-per-node")==str(gpus),"Run GPU argv mismatch")
    within(receipt,notebook)
    return receipt

def quality_check(root,run,inspection,env_root=None,tokenizer_path=None):
    sys.path.insert(0,str(root))
    from tools.connector_quality import evaluate
    env_root=Path(env_root) if env_root is not None else Path("/opt/workshop-env")
    tokenizer_path=Path(tokenizer_path) if tokenizer_path is not None else root/".cache/connector-assets/model/tokenizer.json"
    report=evaluate(run,tokenizer_path,inspector_path=env_root/"inspect_run.py")
    require(report["schema_version"]==1,"Unknown classroom-quality schema")
    require(report["classroom_ready"] is True and report["status"]=="ready_by_quality_floor" and report["failures"]==[],
            "Connector classroom quality failed: "+json.dumps(report["failures"]))
    require(report["run_receipt_sha256"]==digest(run/"run.json"),"Quality result is for another run")
    require(report["task_manifest_sha256"]==inspection["task_manifest_sha256"],"Quality task manifest differs")
    expected={k:v["sha256"] for k,v in inspection["files"].items() if not k.startswith("rollout_eval_")}
    require(set(expected)=={"rollout_0.pt","rollout_1.pt","rollout_2.pt"} and report["sample_file_sha256"]==expected,
            "Quality training sample population differs")
    require(report["reader_sha256"]==report["evaluator_sha256"]==digest(root/"tools/connector_quality.py"),"Quality evaluator source differs")
    require(report["sample_reader_sha256"]==digest(root/"tools/sample_evidence.py"),"Quality sample-reader source differs")
    require(report["tool_cycle_source"]["sha256"]==digest(env_root/"inspect_run.py") and report["tool_cycle_source"]["function"]=="completed_tool_cycle",
            "Quality tool-cycle predicate differs")
    require(report["tokenizer"]["sha256"]==inspection["tokenizer_sha256"],"Quality/inspector tokenizer differs")
    receipt=read(run/"run.json")
    require(report["source_parameters"]=={**{key:receipt[key] for key in ("command","child_run_id","image_id","model_profile","task_profile","source_sha256")}, **provenance.copied_fields(receipt)},
            "Quality run parameters differ")
    require(report["totals"]["attempts"]==36 and sorted(row["task_index"] for row in report["per_task"])==[0,1,2]
            and all(row["task_floor_met"] is True for row in report["per_task"]),"Missing per-task classroom quality")
    return report

def connector_model_contract(root,run,receipt,expected_model_profile=CONNECTOR_PROFILE):
    contracts={"connector":(CONNECTOR_MODEL,"connector-assets.json","connector-assets","Qwen3-4B"),
               "tools17":(SCALING_MODEL,"scaling-assets.json","scaling-assets","Qwen3-1.7B")}
    require(expected_model_profile in contracts,"Unknown expected connector model profile")
    require(receipt["model_profile"]==expected_model_profile,"Wrong connector model profile")
    if expected_model_profile=="tools17":
        require(receipt["task_profile"]=="tools","tools17 is restricted to tools")
    model,lock_name,cache,alias_model=contracts[expected_model_profile]
    lock_path=root/"ops"/lock_name
    lock=read(lock_path)
    models=[entry for entry in lock["assets"] if entry["name"]=="model"]
    require(len(models)==1 and (models[0]["repo_id"],models[0]["revision"])==model,"Connector asset identity differs")
    require(receipt["model_asset_lock"]==lock,"Connector model-asset-lock receipt differs")
    snapshot=run/"source"/lock_name
    require(receipt["source_sha256"][lock_name]==digest(lock_path)==digest(snapshot),
            "Connector model-asset-lock source snapshot differs")
    argv=receipt["command"]
    require(argv.count("--fsdp-cpu-offload")==1 and "--no-fsdp-cpu-offload" not in argv,"Connector requires exactly one FSDP CPU-offload flag")
    require(flag(argv,"--hf-checkpoint")==f"/dli/task/.cache/{cache}/model","Connector checkpoint cache differs")
    require(flag(argv,"--sglang-tokenizer-path")=="/dli/task/.cache/models--Qwen--"+alias_model,"Connector renderer alias differs")
    gpus=flag(argv,"--num-gpus-per-node")
    require(gpus in ("1","2"),"Connector expects one/two GPUs")
    if gpus=="1":
        require(argv.count("--colocate")==1 and "--rollout-num-gpus" not in argv,"One-GPU connector placement differs")
    else:
        require("--colocate" not in argv and flag(argv,"--rollout-num-gpus")=="1","Two-GPU connector placement differs")
    return root/".cache"/cache/"model/tokenizer.json"

def connector_check(root,env_root,run,receipt,profile,*,expected_model_profile=CONNECTOR_PROFILE):
    require(receipt["task_profile"]==profile,"Wrong connector task recipe")
    tokenizer_path=connector_model_contract(root,run,receipt,expected_model_profile)
    argv=receipt["command"]
    for name,value in {"--num-rollout":"3","--rollout-batch-size":"3","--n-samples-per-prompt":"4","--global-batch-size":"12",
                       "--reward-key":"correct","--eval-reward-key":"correct","--rollout-function-path":"verifiers_rollout.VerifiersRolloutFn"}.items():
        require(flag(argv,name)==value,"Connector recipe mismatch: "+name)
    static={"run_rl.py":"run_rl.py","workshop_code_task.py":"workshop_code_task.py","vendor-manifest.json":"vendor-manifest.json","harness-uv.lock":"harness-uv.lock"}
    for snapshot,current in static.items():
        require(receipt["source_sha256"][snapshot]==digest(env_root/current)==digest(run/"source"/snapshot),"Connector source drift: "+snapshot)
    require(receipt["source_sha256"]["connector_helpers.py"]==digest(root/"tools/connector_helpers.py"),"Parent connector source differs")
    if profile=="tools":
        require(receipt["source_sha256"]["tool-env.toml"]==digest(env_root/"tool-env.toml"),"Tool configuration differs")
    else:
        require(receipt["source_sha256"]["transfer-env-template.toml"]==digest(env_root/"transfer-env.toml"),"Transfer template differs")
        controls=read(run/"transfer-controls.json")
        require(controls["task_sha256"]==digest(run/"source/transfer-tasks.json") and controls["all_controls_passed"] is True,"Transfer controls/task bytes differ")
        require(len(controls["tasks"])==3 and all(x["scores"]=={"correct":1.0,"wrong":0.0,"malformed":0.0,"empty":0.0} for x in controls["tasks"]),"Transfer production controls failed")
    inspector=load_module(env_root/"inspect_run.py","expanded_connector_inspector")
    fresh=inspector.inspect(run,tokenizer_path,require_tools=True)
    fresh=json.loads(json.dumps(fresh))
    require(fresh==read(run/"connector-evidence.json"),"Saved connector inspection does not match raw evidence/current inspector")
    summary=read(run/"connector-summary.json")
    require(all(summary[k]==value for k,value in fresh.items()) and summary["production_regrade_verified"] is True,"Connector parent summary differs")
    require(fresh["steps"]==3 and fresh["source_snapshot_verified"] and fresh["receiver_versions"]==[1,2,3,4],"Connector step/source/receiver coverage differs")
    require(all(v["max_gap_through_final_eval_seconds"]<=1 for v in fresh["gpu_memory"].values()),"Connector memory capture has a gap")
    replay=read(run/"connector-regrade.json")
    require(replay["all_correctness_rewards_match"] is True and replay["task_manifest_sha256"]==fresh["task_manifest_sha256"],"Connector regrade missing or mismatched")
    require(replay["reader_sha256"]==digest(env_root/"regrade.py"),"Regrader code differs")
    vendor=read(env_root/"vendor-manifest.json")
    grader=vendor["files"]["code_golf_v1/taskset.py"]
    require(replay["grader_source_sha256"]==grader==digest(env_root/"vendor/code_golf_v1/code_golf_v1/taskset.py"),"Production grader source differs")
    require(len(replay["files"])==len(fresh["files"]) and {x["file"]:x["sha256"] for x in replay["files"]}=={k:v["sha256"] for k,v in fresh["files"].items()},"Regrade file population differs")
    from tools.sample_evidence import read_samples
    for file in replay["files"]:
        samples=read_samples(run/"samples"/file["file"])["samples"]
        expected=[(s["index"],s["metadata"]["verifiers"]["task_index"],s["reward"]["correct"]) for s in samples]
        actual=[(s["sample_index"],s["task_index"],s["stored_correct"]) for s in file["samples"]]
        require(expected==actual and all(s["stored_correct"]==s["regraded_correct"] for s in file["samples"]),"Regrader sample population/reward mismatch")
    if profile=="transfer":
        require(controls["grader_source_sha256"]==grader and summary["task_controls_sha256"]==digest(run/"transfer-controls.json"),"Transfer grader/control provenance differs")
    return {"inspection":fresh,"production_regrade":replay,"quality":quality_check(root,run,fresh,env_root,tokenizer_path=tokenizer_path)}
