"""報表設定精靈的流程圖：先用一句話產生草案，只問草案缺的欄位，確認後才寫檔。

describe ─→ (缺的第一題) format／summary／decimals／title ─→ … ─→ confirm
confirm ─寫出→ build → END
        ─修改→ pick_edit ─→ 選到的那一題 ─→ confirm
        ─取消→ restart ─→ describe

節點只呼叫 ops；LLM 只做兩件事：把一句話抽成草案、把一句話對到選項。
結果都經 ops 驗證；下一步去哪、能不能寫檔，都由程式決定。
"""
import json
import re
from pathlib import Path

from ..core import ops, report
from ..core.errors import OpError
from .engine import END, Ask, Graph, Node

PROMPTS = Path(__file__).with_name("prompts")
QUESTIONS = ("format", "summary", "decimals", "title")
LABELS = {"describe": "描述", "format": "格式", "summary": "合計列", "decimals": "小數位數",
          "title": "標題", "confirm": "確認", "build": "寫出", "pick_edit": "選要改的", "restart": "重來"}
SHOWN = ("describe", "format", "summary", "decimals", "title", "confirm", "build")   # 步驟清單顯示的節點


def _prompt(name: str, **values) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").format(**values)


def _call(llm, prompt: str):
    if llm is None:
        return None
    try:
        return llm(prompt).strip()
    except Exception:               # LLM 掛掉、逾時、回傳格式不對：當作沒有 LLM
        return None


# ---- parse：把回答變成值 ----------------------------------------------------
def parse_describe(answer: str, q: Ask, llm) -> dict:
    """一句話 → 草案（dict）。抽不出來就回空草案，流程改成逐題問，不算錯。"""
    text = answer.strip()
    raw = _call(llm, _prompt("extract", answer=text)) if text else None
    draft = {}
    if raw:
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            draft = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            draft = {}
    return {"text": text, "draft": draft if isinstance(draft, dict) else {}}


def parse_choice(answer: str, q: Ask, llm) -> dict:
    a = answer.strip()
    if a in q.options:              # 按鈕點的，或剛好打對：不用 LLM
        return {"value": a, "by": "user"}
    picked = _call(llm, _prompt("choice", question=q.prompt, options=" / ".join(q.options), answer=a))
    if picked in q.options:         # LLM 的結果只接受白名單裡的值
        return {"value": picked, "by": "llm"}
    raise OpError("INVALID_VALUE", f"看不懂「{a}」，請從 {'、'.join(q.options)} 選一個")


def parse_exact(answer: str, q: Ask, llm) -> dict:
    """有副作用的確認：只收選項本身（按鈕），不經 LLM 解讀。"""
    a = answer.strip()
    if a not in q.options:
        raise OpError("INVALID_VALUE", f"請按 {'、'.join(q.options)} 其中一個按鈕")
    return {"value": a, "by": "user"}


def parse_text(answer: str, q: Ask, llm) -> dict:
    return {"value": answer, "by": "user"}     # 自由文字是系統沒有的資料，不經 LLM


# ---- 路由 --------------------------------------------------------------------
def next_missing(job) -> str:
    missing = ops.missing_fields(job)
    return missing[0] if missing else "confirm"


TO_NEXT = (next_missing, {**{n: n for n in QUESTIONS}, "confirm": "confirm"})


def _summary_line(job) -> str:
    s = job["settings"]
    parts = [f"格式 {s['format']}"]
    if s["format"] == "markdown":
        parts.append("合計列 " + ("要" if s["summary"] else "不要"))
    parts += [f"小數 {s['decimals']} 位", f"標題「{s['title']}」"]
    return "、".join(parts)


def _editable(job) -> tuple:
    keys = ["format"] + (["summary"] if job["settings"]["format"] == "markdown" else []) + ["decimals", "title"]
    return tuple(LABELS[k] for k in keys)


def _remember(job, value):          # 暫存確認／修改的選擇，給下一個 router 用（router 會取走）
    job["_answer"] = value


def build_graph() -> Graph:
    return (Graph()
            .add(Node("describe",
                      ask=lambda j: Ask("用一句話描述你要的報表；也可以留空，改成逐題回答。", "text"),
                      parse=parse_describe,
                      apply=lambda j, r: ops.apply_draft(j, r["draft"], "llm", r["text"])),
                 then=TO_NEXT)
            .add(Node("format", ask=lambda j: Ask("輸出成哪種格式？", "choice", report.FORMATS),
                      parse=parse_choice,
                      apply=lambda j, r: ops.set_format(j, r["value"], r["by"])),
                 then=TO_NEXT)
            .add(Node("summary", ask=lambda j: Ask("表格最後要不要加合計列？", "choice", ("要", "不要")),
                      parse=parse_choice,
                      apply=lambda j, r: ops.set_summary(j, r["value"] == "要", r["by"])),
                 then=TO_NEXT)
            .add(Node("decimals", ask=lambda j: Ask("數字要留幾位小數？", "choice",
                                                    tuple(str(d) for d in report.DECIMALS)),
                      parse=parse_choice,
                      apply=lambda j, r: ops.set_decimals(j, int(r["value"]), r["by"])),
                 then=TO_NEXT)
            .add(Node("title", ask=lambda j: Ask(f"報表標題？（目前是「{j['settings']['title']}」）", "text"),
                      parse=parse_text,
                      apply=lambda j, r: ops.set_title(j, r["value"], r["by"])),
                 then=TO_NEXT)
            .add(Node("confirm", ask=lambda j: Ask(f"{_summary_line(j)}。\n要寫出 {ops.output_path(j)} 嗎？",
                                                   "confirm", ("寫出", "修改", "取消")),
                      parse=parse_exact,
                      apply=lambda j, r: _remember(j, r["value"])),
                 then=(lambda j: {"寫出": "go", "修改": "edit", "取消": "restart"}[j.pop("_answer")],
                       {"go": "build", "edit": "pick_edit", "restart": "restart"}))
            .add(Node("pick_edit", ask=lambda j: Ask("要改哪一項？", "choice", _editable(j)),
                      parse=parse_choice,
                      apply=lambda j, r: _remember(j, r["value"])),
                 then=(lambda j: {v: k for k, v in LABELS.items()}[j.pop("_answer")],
                       {n: n for n in QUESTIONS}))
            .add(Node("restart", act=ops.reset), then="describe")
            .add(Node("build", act=ops.build), then=END)   # 有副作用：前面一定是 confirm
            .compile())


GRAPH = build_graph()


def new_run() -> dict:
    return {"node": GRAPH.start, "retry": 0, "trail": []}
