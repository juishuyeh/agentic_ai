"""圖控制流程的引擎：Ask／Node／Graph／step。不 import LLM SDK、不 import 介面。"""
from dataclasses import asdict, dataclass
from typing import Callable

from ..core.errors import OpError

END, MAX_STEPS, MAX_RETRY = "__end__", 50, 3


@dataclass(frozen=True)
class Ask:                          # 要問人的東西；前端依 kind 畫成按鈕或對話
    prompt: str
    kind: str = "text"              # choice | text | confirm
    options: tuple = ()


@dataclass(frozen=True)
class Node:
    name: str
    ask: Callable | None = None     # job -> Ask：停下來問人
    parse: Callable | None = None   # (answer, ask, llm 或 None) -> 值；失敗丟 OpError
    apply: Callable | None = None   # (job, 值) -> None：只呼叫 ops
    act: Callable | None = None     # job -> None：不用問人的步驟


class Graph:
    def __init__(self):
        self.nodes, self.edges, self.start = {}, {}, None

    def add(self, node, then):      # then = "下一個" 或 (router, {標籤: 下一個})
        self.nodes[node.name], self.edges[node.name] = node, then
        self.start = self.start or node.name
        return self

    def targets(self, name):
        e = self.edges[name]
        return [e] if isinstance(e, str) else list(e[1].values())

    def compile(self):              # 建圖時擋掉：指向不存在的節點、走不到的節點
        for n in self.nodes:
            bad = [t for t in self.targets(n) if t != END and t not in self.nodes]
            if bad:
                raise ValueError(f"{n} → {bad}：節點不存在")
        seen, todo = set(), [self.start]
        while todo:
            n = todo.pop()
            if n != END and n not in seen:
                seen.add(n)
                todo += self.targets(n)
        if rest := set(self.nodes) - seen:
            raise ValueError(f"走不到：{sorted(rest)}")
        return self

    def next(self, name, job):
        e = self.edges[name]
        if isinstance(e, str):
            return e
        label = e[0](job)           # router 只能回白名單裡的標籤，不猜
        if label not in e[1]:
            raise OpError("INVALID_STEP", f"{name} 回了未定義的 {label!r}")
        return e[1][label]


def step(g, job, run, answer=None, llm=None):
    """走到需要人回答或 END 為止。run = {"node", "retry", "trail"}，和 job 一起存檔。

    回傳值的 applied 是這次回答經 apply（ops）處理後的回傳，讓前端能顯示哪些值被接受、哪些被拒絕。
    """
    extra = {}
    for _ in range(MAX_STEPS):
        if run["node"] == END:
            return {"status": "done", **extra}
        node = g.nodes.get(run["node"])
        if node is None:            # 圖改版後，舊存檔停的節點可能已經不存在
            raise OpError("INVALID_JOB", f"存檔停在 {run['node']!r}，圖裡沒有這個節點")
        if node.ask:
            q = node.ask(job)
            if answer is None:
                return {"status": "ask", "node": node.name, "ask": asdict(q), **extra}
            try:
                use_llm = llm if run["retry"] < MAX_RETRY else None  # 失敗太多次：只收選項
                applied = node.apply(job, node.parse(answer, q, use_llm))
                if applied is not None:
                    extra = {"applied": applied}
            except OpError as e:
                run["retry"] += 1
                return {"status": "ask", "node": node.name, "ask": asdict(q),
                        "error": {"code": e.code, "message": e.message}}
            answer, run["retry"] = None, 0
        else:
            node.act(job)
        run["trail"].append(node.name)
        run["node"] = g.next(node.name, job)
    raise OpError("INVALID_STEP", f"超過 {MAX_STEPS} 步，圖可能有迴圈")
