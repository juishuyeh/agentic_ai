"""一案的狀態存成 JSON：設定、每個值的來源、流程停在哪。資料本身不存，產生時重算。"""
import json
from pathlib import Path

from .errors import OpError

SCHEMA = 1


def save(path: str, job: dict, run: dict) -> None:
    data = {"schema": SCHEMA, "job": job, "run": run}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load(path: str) -> tuple[dict, dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise OpError("INVALID_JOB", f"讀不了 {path}：{e}") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise OpError("INVALID_JOB", f"{path} 不是這個版本的 job 檔")
    job, run = data.get("job"), data.get("run")
    if not isinstance(job, dict) or not isinstance(run, dict) or "node" not in run:
        raise OpError("INVALID_JOB", f"{path} 缺少 job 或 run")
    run.setdefault("retry", 0)
    run.setdefault("trail", [])
    return job, run
