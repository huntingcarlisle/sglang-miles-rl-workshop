"""Task-prompt adaptation over the unchanged released CodeGolfTask contract."""
import code_golf_v1
from pathlib import Path
from typing import Optional
import re
import verifiers.v1 as vf
from code_golf_v1.taskset import CodeGolfData, CodeGolfTask, SYSTEM
import importlib.util


def read_task_packet(path, digest):
    # Miles/Megatron also have a tools package; do not resolve that namespace here.
    helper = Path("/dli/task/tools/connector_helpers.py")
    spec = importlib.util.spec_from_file_location("_sglang_miles_workshop_task_data", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_task_packet(path, digest)


class WorkshopTasksetConfig(vf.TasksetConfig):
    tasks_path: Optional[str] = None
    tasks_sha256: Optional[str] = None

class WorkshopCodeTaskset(vf.Taskset[CodeGolfTask, WorkshopTasksetConfig]):
    def load(self):
        if self.config.tasks_path is None:
            if self.config.tasks_sha256 is not None:
                raise ValueError("A task checksum requires a task file")
            tasks = code_golf_v1.CodeGolfTaskset(self.config).load()
        else:
            if not self.config.tasks_sha256 or not re.fullmatch(r"[0-9a-f]{64}", self.config.tasks_sha256):
                raise ValueError("Transfer workers require the captured task SHA256")
            path = Path(self.config.tasks_path)
            if not path.is_absolute():
                raise ValueError("Transfer workers require an absolute captured task path")
            rows, _, _ = read_task_packet(path, self.config.tasks_sha256)
            tasks = [CodeGolfTask(CodeGolfData(**{**row, "prompt": f"{SYSTEM}\n\n{row['prompt']}"}), self.config.task) for row in rows]
        for task in tasks:
            if task.data.name == "fibonacci":
                task.data = task.data.model_copy(update={"prompt": task.data.prompt + "\nDefine F0=0, F1=1, and Fn=F(n-1)+F(n-2). Print exactly F0 through F9 in order, separated by single spaces. Count ten sequence elements; do not stop based on their numeric value."})
            task.data = task.data.model_copy(update={"prompt": task.data.prompt + "\n\nBefore your final answer, use the bash tool to run your proposed Python program. Inspect the output and any error, and fix the program if necessary. Then return the final program in one Python code block."})
            if self.config.tasks_path is not None:
                task.data = task.data.model_copy(update={"prompt": task.data.prompt + "\n\nWhen using bash to run Python, send the program through standard input with a quoted heredoc: python3 - <<'PY'\\n<your Python program>\\nPY. Put the entire shell command in the existing tool's command JSON field, using valid JSON escaping for quotes and newlines. Avoid python -c and python3 -c; the heredoc removes nested shell quoting, but does not remove the need for valid JSON."})
                task.data = task.data.model_copy(update={"prompt": task.data.prompt + "\n\nFor your final assistant response, return exactly one fenced Python code block containing the self-contained program. Include nothing before or after it. Do not show the program's output, and do not include another code block."})
        return tasks

__all__ = ["WorkshopCodeTaskset"]
