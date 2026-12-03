import json

import pytest

from wizard.core import job as jobfile
from wizard.core import ops
from wizard.core.errors import OpError
from wizard.flow.engine import MAX_RETRY, step
from wizard.flow.report_flow import GRAPH, new_run
from wizard.llm import KeywordDemoLLM, TracedLLM, make_llm

demo = KeywordDemoLLM()


def drafter(draft):
    """假 LLM：抽取時回固定草案，對選項時回 NONE。"""
    return lambda p: json.dumps(draft) if "抽出報表設定" in p else "NONE"


def run_answers(tmp_path, answers, llm=demo):
    job, run = ops.new_job(str(tmp_path)), new_run()
    r = step(GRAPH, job, run)
    for a in answers:
        r = step(GRAPH, job, run, a, llm)
    return job, run, r


def test_full_description_goes_straight_to_confirm(tmp_path):
    llm = drafter({"format": "markdown", "summary": True, "decimals": 2, "title": "Q3 季報"})
    job, run, r = run_answers(tmp_path, ["給主管看的 Q3 季報，金額取兩位，最後加總"], llm)
    assert r["node"] == "confirm"
    assert r["applied"]["applied"] == {"format": "markdown", "summary": True, "decimals": 2, "title": "Q3 季報"}
    assert job["provenance"] == {"format": "llm", "summary": "llm", "decimals": "llm", "title": "llm"}
    r = step(GRAPH, job, run, "寫出", llm)
    assert r["status"] == "done" and (tmp_path / "Q3 季報.md").exists()
    assert run["trail"] == ["describe", "confirm", "build"]


def test_partial_draft_asks_only_missing(tmp_path):
    job, run, r = run_answers(tmp_path, ["excel 要能開的週報"], drafter({"format": "csv", "title": "週報"}))
    assert r["node"] == "decimals"                  # 格式、標題已有；csv 沒有合計列這題
    r = step(GRAPH, job, run, "0", None)
    assert r["node"] == "confirm"


def test_invalid_draft_fields_are_dropped_and_asked(tmp_path):
    llm = drafter({"format": "xlsx", "decimals": 7, "title": "OK", "color": "red"})
    job, run, r = run_answers(tmp_path, ["隨便說"], llm)
    assert set(r["applied"]["rejected"]) == {"format", "decimals"}
    assert r["applied"]["ignored"] == ["color"]
    assert r["node"] == "format" and job["settings"]["title"] == "OK"


def test_empty_description_or_no_llm_asks_everything(tmp_path):
    for answers, llm in ((["  "], demo), (["給主管看的季報"], None)):
        job, run, r = run_answers(tmp_path, answers, llm)
        assert r["node"] == "format"
        assert ops.missing_fields(job) == ["format", "decimals", "title"]


def test_garbage_llm_output_means_empty_draft(tmp_path):
    for out in ("不是 JSON", "[1, 2]", "{壞掉的"):
        job, run, r = run_answers(tmp_path, ["季報"], lambda p, out=out: out)
        assert r["node"] == "format" and r["applied"]["applied"] == {}


def test_confirm_only_accepts_buttons(tmp_path):
    llm = lambda p: "寫出"                           # 就算 LLM 想幫忙說「寫出」也不算
    job, run, r = run_answers(tmp_path, ["", "csv", "0", "t"], llm=None)
    r = step(GRAPH, job, run, "好啊", llm)
    assert r["node"] == "confirm" and r["error"]["code"] == "INVALID_VALUE"
    assert job["output"] is None


def test_edit_from_confirm_changes_one_field(tmp_path):
    llm = drafter({"format": "markdown", "summary": True, "decimals": 2, "title": "季報"})
    job, run, r = run_answers(tmp_path, ["描述", "修改"], llm)
    assert r["node"] == "pick_edit" and "合計列" in r["ask"]["options"]
    r = step(GRAPH, job, run, "小數位數", llm)
    assert r["node"] == "decimals"
    r = step(GRAPH, job, run, "0", llm)
    assert r["node"] == "confirm" and job["settings"]["decimals"] == 0
    assert job["provenance"]["decimals"] == "user"


def test_cancel_resets_and_returns_to_describe(tmp_path):
    llm = drafter({"format": "json", "decimals": 1, "title": "x"})
    job, run, r = run_answers(tmp_path, ["描述", "取消"], llm)
    assert r["node"] == "describe" and job["settings"]["format"] is None
    assert job["settings"]["out_dir"] == str(tmp_path.resolve())
    assert not list(tmp_path.iterdir())


def test_llm_failure_degrades(tmp_path):
    def broken(prompt):
        raise TimeoutError("endpoint down")
    job, run, r = run_answers(tmp_path, ["季報", "excel 那種"], llm=broken)
    assert r["node"] == "format" and r["error"]["code"] == "INVALID_VALUE"
    assert step(GRAPH, job, run, "csv", broken)["node"] == "decimals"


def test_retry_limit_stops_calling_llm(tmp_path):
    calls = []
    llm = lambda p: calls.append(p) or "NONE"
    run_answers(tmp_path, [""] + ["那個"] * (MAX_RETRY + 2), llm=llm)
    assert len(calls) == MAX_RETRY


def test_save_load_at_every_node_equals_uninterrupted(tmp_path):
    answers = ["要寫成文件", "要", "3", "季報", "寫出"]
    llm = drafter({"format": "markdown"})
    a = tmp_path / "a"
    run_answers(a, answers, llm)
    expected = (a / "季報.md").read_text(encoding="utf-8")
    for cut in range(len(answers)):
        out = tmp_path / f"cut{cut}"
        job, run = ops.new_job(str(out)), new_run()
        step(GRAPH, job, run)
        for i, ans in enumerate(answers):
            if i == cut:                            # 中途存檔再載回
                jobfile.save(tmp_path / "j.json", job, run)
                job, run = jobfile.load(tmp_path / "j.json")
            step(GRAPH, job, run, ans, llm)
        assert (out / "季報.md").read_text(encoding="utf-8") == expected


def test_demo_llm_extracts_fixed_phrases():
    assert demo.extract("給主管看的Q3季報，金額取兩位，最後加總") == {"summary": True, "decimals": 2, "title": "Q3季報"}
    assert demo.extract("excel 用，不要合計")["summary"] is False


def test_bad_job_files(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": 99}), encoding="utf-8")
    with pytest.raises(OpError) as e:
        jobfile.load(p)
    assert e.value.code == "INVALID_JOB"
    with pytest.raises(OpError) as e:
        step(GRAPH, ops.new_job(str(tmp_path)), {"node": "removed", "retry": 0, "trail": []})
    assert e.value.code == "INVALID_JOB"


def test_make_llm_without_config_uses_demo(tmp_path):
    llm, label = make_llm({}, tmp_path / "none.json")
    assert isinstance(llm.inner, KeywordDemoLLM) and "示範" in label


def test_make_llm_env_overrides_and_never_shows_key(tmp_path):
    llm, label = make_llm({"LLM_BASE_URL": "http://h:4000/v1", "LLM_MODEL": "m", "LLM_API_KEY": "secret"},
                          tmp_path / "none.json")
    assert "m" in label and "h" in label
    assert "secret" not in label + repr(llm.inner)


def test_make_llm_from_config_reads_key_from_named_env(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"llm": {"base_url": "http://h/v1", "model": "m", "api_key_env": "MY_KEY"}}),
                   encoding="utf-8")
    llm, label = make_llm({"MY_KEY": "k-123"}, cfg)
    assert llm.inner._api_key == "k-123" and "k-123" not in label + repr(llm.inner)
    llm, label = make_llm({}, cfg)                          # 環境變數不在：退回示範，說清楚原因
    assert isinstance(llm.inner, KeywordDemoLLM) and "MY_KEY" in label


def test_traced_llm_records_failures(tmp_path):
    def broken(p):
        raise TimeoutError("slow")
    llm = TracedLLM(broken, "x")
    run_answers(tmp_path, ["季報"], llm=llm)
    assert llm.drain()[0]["error"].startswith("TimeoutError")
