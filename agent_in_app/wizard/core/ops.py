"""指令層：每個使用者動作一個函式。參數與回傳都能轉 JSON；錯誤丟 OpError。

by 參數記錄值是誰給的：user（人直接選或打）／llm（LLM 從人話對應出來）／default。
"""
from pathlib import Path

from . import report
from .errors import OpError


def new_job(out_dir: str | None = None) -> dict:
    return {
        "schema": 1,
        "settings": {"format": None, "summary": False, "decimals": 2, "title": "月報",
                     "out_dir": str(Path(out_dir or Path.cwd() / "wizard_out").resolve())},
        "provenance": {"decimals": "default", "title": "default", "summary": "default"},
        "description": "",
        "output": None,
    }


def _set(job, key, value, by):
    job["settings"][key] = value
    job["provenance"][key] = by
    return {key: value, "by": by}


def set_format(job, value: str, by: str = "user") -> dict:
    if value not in report.FORMATS:
        raise OpError("INVALID_VALUE", f"格式只能是 {'、'.join(report.FORMATS)}")
    return _set(job, "format", value, by)


def set_summary(job, on: bool, by: str = "user") -> dict:
    if not isinstance(on, bool):
        raise OpError("INVALID_VALUE", "合計列只能是開或關")
    return _set(job, "summary", on, by)


def set_decimals(job, n, by: str = "user") -> dict:
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise OpError("INVALID_VALUE", "小數位數要是整數") from None
    if n not in report.DECIMALS:
        raise OpError("INVALID_VALUE", "小數位數只能是 0～4")
    return _set(job, "decimals", n, by)


def set_title(job, text: str, by: str = "user") -> dict:
    text = (text or "").strip()
    if not text:
        raise OpError("INVALID_VALUE", "標題不能空白")
    if len(text) > 40:
        raise OpError("INVALID_VALUE", "標題最多 40 個字")
    if bad := sorted(set(text) & report.BAD_TITLE_CHARS):
        raise OpError("INVALID_VALUE", f"標題不能有這些字元：{' '.join(bad)}")
    return _set(job, "title", text, by)


def set_out_dir(job, path: str) -> dict:
    p = Path(path).expanduser()
    if p.exists() and not p.is_dir():
        raise OpError("INVALID_VALUE", f"{p} 不是資料夾")
    return _set(job, "out_dir", str(p.resolve()), "user")


SETTERS = {"format": set_format, "summary": set_summary, "decimals": set_decimals, "title": set_title}


def apply_draft(job, draft: dict, by: str = "llm", description: str = "") -> dict:
    """一次套用一份草案。每個欄位各自驗證：合法的寫入，不合法的略過並回報原因，不整批失敗。"""
    applied, rejected = {}, {}
    draft = draft if isinstance(draft, dict) else {}
    for key, setter in SETTERS.items():          # 依序：先有 format，summary 才有意義
        if draft.get(key) is None:
            continue
        try:
            setter(job, draft[key], by)
            applied[key] = job["settings"][key]
        except OpError as e:
            rejected[key] = f"{draft[key]!r}：{e.message}"
    job["description"] = description
    return {"applied": applied, "rejected": rejected,
            "ignored": sorted(k for k in draft if k not in SETTERS)}


def missing_fields(job) -> list[str]:
    """還沒有人（或 LLM）給過值的欄位，依提問順序。合計列只有 markdown 才需要。"""
    s, prov = job["settings"], job["provenance"]
    order = ["format"] + (["summary"] if s["format"] == "markdown" else []) + ["decimals", "title"]
    return [k for k in order if prov.get(k) not in ("user", "llm")]


def reset(job) -> dict:
    fresh = new_job(job["settings"]["out_dir"])
    job.clear()
    job.update(fresh)
    return {"reset": True}


def output_path(job) -> str:
    s = job["settings"]
    if not s["format"]:
        raise OpError("EMPTY", "還沒選輸出格式")
    return str(Path(s["out_dir"]) / report.file_name(s))


def preview(job) -> str:
    if not job["settings"]["format"]:
        return ""
    return report.render(job["settings"])


def build(job) -> dict:
    path = Path(output_path(job))
    text = report.render(job["settings"])
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except PermissionError:
        raise OpError("FILE_LOCKED", f"{path} 寫不進去（被別的程式開著或沒有權限）") from None
    job["output"] = str(path)
    return {"path": str(path), "bytes": len(text.encode("utf-8"))}
