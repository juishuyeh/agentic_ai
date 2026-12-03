# test_flow_min.py：流程定義＋假 LLM 的測試
import json

import pytest

from flow_min import END, MAX_RETRY, Ask, Graph, Node, OpError, step


def parse_choice(answer, q, llm):
    if answer in q.options:         # 按鈕點的：不用 LLM
        return answer
    picked = llm(f"選項：{list(q.options)}\n回答：{answer}\n只回一個選項或 NONE").strip() if llm else None
    if picked not in q.options:     # LLM 的結果照樣驗證
        raise OpError("INVALID_VALUE", f"請從 {list(q.options)} 選一個")
    return picked


g = (Graph()
     .add(Node("fmt", ask=lambda j: Ask("輸出格式？", "choice", ("xlsx", "csv")),
               parse=parse_choice, apply=lambda j, v: j.update(fmt=v)),
          then=(lambda j: "sheet" if j["fmt"] == "xlsx" else "plain",
                {"sheet": "summary", "plain": "confirm"}))
     .add(Node("summary", ask=lambda j: Ask("要不要總覽頁？", "choice", ("要", "不要")),
               parse=parse_choice, apply=lambda j, v: j.update(summary=v == "要")),
          then="confirm")
     .add(Node("confirm", ask=lambda j: Ask(f"要寫出 out.{j['fmt']} 嗎？", "confirm", ("寫出", "取消")),
               parse=lambda a, q, llm: parse_choice(a, q, None),   # 確認只收按鈕，不經 LLM
               apply=lambda j, v: j.update(go=v == "寫出")),
          then=(lambda j: "go" if j["go"] else "back", {"go": "build", "back": "fmt"}))
     .add(Node("build", act=lambda j: j.update(out=f"out.{j['fmt']}")), then=END)  # 有副作用：前面一定是 confirm
     .compile())


def new_run():
    return {"node": g.start, "retry": 0, "trail": []}


def rt(x):                          # 模擬存檔再載回
    return json.loads(json.dumps(x))


def test_flow_with_fake_llm():
    fake = lambda p: "xlsx" if "excel" in p else "NONE"   # 假 LLM：結果固定
    job, run = {}, new_run()
    assert step(g, job, run)["node"] == "fmt"
    assert step(g, job, run, "excel 那種", fake)["node"] == "summary"
    job, run = rt(job), rt(run)
    assert step(g, job, run, "隨便", fake)["error"]["code"] == "INVALID_VALUE"
    assert step(g, job, run, "要", fake)["ask"]["kind"] == "confirm"   # 寫檔前停下來
    assert "out" not in job
    assert step(g, job, run, "寫出", fake)["status"] == "done"
    assert job == {"fmt": "xlsx", "summary": True, "go": True, "out": "out.xlsx"}
    assert run["trail"] == ["fmt", "summary", "confirm", "build"]


def test_without_llm_options_still_work():
    job, run = {}, new_run()
    step(g, job, run)
    step(g, job, run, "csv")        # llm=None：只收選項本身
    assert step(g, job, run, "寫出")["status"] == "done"
    assert job["out"] == "out.csv"


def test_retry_limit_turns_llm_off():
    calls = []
    fake = lambda p: calls.append(p) or "NONE"
    job, run = {}, new_run()
    step(g, job, run)
    for _ in range(MAX_RETRY + 2):
        step(g, job, run, "那個", fake)
    assert len(calls) == MAX_RETRY  # 用完上限後不再呼叫 LLM


def test_router_unknown_label():
    bad = Graph().add(Node("a", act=lambda j: None), then=(lambda j: "x", {"y": END})).compile()
    with pytest.raises(OpError) as e:
        step(bad, {}, {"node": "a", "retry": 0, "trail": []})
    assert e.value.code == "INVALID_STEP"


def test_saved_node_missing():
    with pytest.raises(OpError) as e:
        step(g, {}, {"node": "old", "retry": 0, "trail": []})
    assert e.value.code == "INVALID_JOB"


def test_compile_rejects_missing_node():
    with pytest.raises(ValueError, match="不存在"):
        Graph().add(Node("a", act=lambda j: None), then="b").compile()
