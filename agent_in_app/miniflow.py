"""miniflow：用圖控制 agent 流程的最小引擎（概念驗證）。

引擎部分（Ask／Node／Graph／step）不 import 任何 LLM 或介面套件；LLM 以函式參數傳入。
執行本檔會用假 LLM 跑一次示範流程，並在每一步把狀態轉成 JSON 再載回，模擬存檔。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable

END = "__end__"
MAX_STEPS = 50
MAX_RETRY = 3   # LLM 解析失敗幾次後退回「只收白名單」


class OpError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


# ---- 圖的定義 --------------------------------------------------------------
@dataclass(frozen=True)
class Ask:
    """需要使用者提供的資料。frontend 依 kind 決定畫成按鈕、輸入框或聊天訊息。"""
    prompt: str
    kind: str = "text"                 # choice | text | confirm
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class Node:
    name: str
    ask: Callable[[dict], Ask] | None = None          # 有 → 停下來問人
    parse: Callable[[str, Ask, Callable | None], object] | None = None
    apply: Callable[[dict, object], None] | None = None  # 呼叫 ops 改 job
    act: Callable[[dict], None] | None = None          # 沒有 ask 的自動步驟


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: dict[str, str | tuple[Callable[[dict], str], dict[str, str]]] = field(default_factory=dict)
    start: str = ""

    def add(self, node: Node, then):
        self.nodes[node.name] = node
        self.edges[node.name] = then
        self.start = self.start or node.name
        return self

    def compile(self) -> "Graph":
        """建圖時就擋掉：指向不存在的節點、走不到的節點、走不到 END。"""
        targets = lambda e: [e] if isinstance(e, str) else list(e[1].values())
        for name, e in self.edges.items():
            for t in targets(e):
                if t != END and t not in self.nodes:
                    raise ValueError(f"{name} → {t}：節點不存在")
        seen, todo = set(), [self.start]
        while todo:
            n = todo.pop()
            if n in seen or n == END:
                continue
            seen.add(n)
            todo += targets(self.edges[n])
        if unreachable := set(self.nodes) - seen:
            raise ValueError(f"走不到的節點：{sorted(unreachable)}")
        return self

    def next(self, name: str, job: dict) -> str:
        e = self.edges[name]
        if isinstance(e, str):
            return e
        router, table = e
        label = router(job)
        if label not in table:                 # router 只能回白名單裡的標籤，不猜
            raise OpError("INVALID_STEP", f"{name} 的 router 回了未定義的 {label!r}")
        return table[label]


# ---- 執行：一次 step 走到「需要人」或 END 為止 -----------------------------
@dataclass
class Run:
    node: str
    retry: int = 0
    trail: list[str] = field(default_factory=list)


def step(g: Graph, job: dict, run: Run, answer: str | None = None, llm=None) -> dict:
    for _ in range(MAX_STEPS):
        if run.node == END:
            return {"status": "done", "job": job}
        node = g.nodes[run.node]
        if node.ask:
            q = node.ask(job)
            if answer is None:
                return {"status": "ask", "node": node.name, "ask": asdict(q)}
            try:
                node.apply(job, node.parse(answer, q, llm if run.retry < MAX_RETRY else None))
            except OpError as e:
                run.retry += 1
                return {"status": "ask", "node": node.name, "ask": asdict(q),
                        "error": {"code": e.code, "message": e.message}}
            answer, run.retry = None, 0
        else:
            node.act(job)
        run.trail.append(node.name)
        run.node = g.next(node.name, job)
    raise OpError("INVALID_STEP", f"超過 {MAX_STEPS} 步，圖可能有迴圈")


# ---- parse 工具：LLM 只負責「把人話對到白名單」，驗證永遠在程式 ----------------
def parse_choice(answer: str, q: Ask, llm) -> str:
    if answer in q.options:                      # 按鈕點的，不用 LLM
        return answer
    if llm is None:
        raise OpError("INVALID_VALUE", f"請從 {list(q.options)} 選一個")
    picked = llm(f"把使用者的回答對應到其中一個選項，只回選項本身或 NONE。\n"
                 f"選項：{list(q.options)}\n回答：{answer}").strip()
    if picked not in q.options:
        raise OpError("INVALID_VALUE", f"看不懂「{answer}」，請從 {list(q.options)} 選一個")
    return picked


def parse_number(answer: str, q: Ask, llm) -> float:
    try:
        return float(answer)
    except ValueError:
        if llm is None:
            raise OpError("INVALID_VALUE", "請輸入數字，例如 0.05") from None
        raw = llm(f"把這段話轉成一個小數，只回數字或 NONE：{answer}").strip()
        try:
            return float(raw)
        except ValueError:
            raise OpError("INVALID_VALUE", f"看不懂「{answer}」，請輸入數字") from None


# ---- 示範：一個「設定很不友善」的小工具 -------------------------------------
# 這些是 core/ops.py 既有的函式，流程只呼叫它們
def set_format(job, v):
    job["format"] = v


def set_threshold(job, v):
    if not 0 < v < 1:
        raise OpError("INVALID_VALUE", "門檻要在 0 和 1 之間")
    job["threshold"] = v


def build(job):
    job["output"] = f"report.{job['format']}"


g = (Graph()
     .add(Node("format", ask=lambda j: Ask("輸出要哪種格式？", "choice", ("xlsx", "pdf", "csv")),
               parse=parse_choice, apply=set_format),
          then=(lambda j: "need_threshold" if j["format"] != "csv" else "skip",
                {"need_threshold": "threshold", "skip": "confirm"}))
     .add(Node("threshold", ask=lambda j: Ask("異常門檻（0～1）？", "text"),
               parse=parse_number, apply=set_threshold), then="confirm")
     .add(Node("confirm", ask=lambda j: Ask(f"確認產生 {j}？", "confirm", ("是", "否")),
               parse=parse_choice, apply=lambda j, v: j.__setitem__("confirmed", v == "是")),
          then=(lambda j: "yes" if j["confirmed"] else "no", {"yes": "build", "no": "format"}))
     .add(Node("build", act=build), then=END)
     .compile())


if __name__ == "__main__":
    def llm(p):
        tail = p.rsplit("回答：", 1)[-1] if "回答：" in p else p.rsplit("：", 1)[-1]
        return {"大概百分之五": "0.05", "excel 那種": "xlsx"}.get(tail.strip(), "NONE")

    job, run = {}, Run(g.start)
    print(step(g, job, run))
    for ans in ["excel 那種", "很高", "2", "大概百分之五", "是"]:
        r = step(g, job, run, ans, llm)
        print(ans, "→", json.dumps(r, ensure_ascii=False))
        # 每一步都可以存檔再載回（checkpoint = job + run）
        job, run = json.loads(json.dumps(job)), Run(**json.loads(json.dumps(asdict(run))))
    print("trail:", run.trail)
