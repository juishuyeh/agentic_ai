import pytest

from wizard.core import ops
from wizard.core.errors import OpError


def job(tmp_path):
    return ops.new_job(str(tmp_path))


@pytest.mark.parametrize("fn,value", [
    (ops.set_format, "xlsx"), (ops.set_decimals, 7), (ops.set_decimals, "兩"),
    (ops.set_title, "  "), (ops.set_title, "a/b"), (ops.set_title, "字" * 41), (ops.set_summary, "要"),
])
def test_invalid_values_change_nothing(tmp_path, fn, value):
    j = job(tmp_path)
    before = repr(j)
    with pytest.raises(OpError) as e:
        fn(j, value)
    assert e.value.code == "INVALID_VALUE"
    assert repr(j) == before


def test_build_needs_format(tmp_path):
    with pytest.raises(OpError) as e:
        ops.build(job(tmp_path))
    assert e.value.code == "EMPTY"


def test_build_markdown_with_summary(tmp_path):
    j = job(tmp_path)
    ops.set_format(j, "markdown")
    ops.set_summary(j, True)
    ops.set_decimals(j, 1, by="llm")
    ops.set_title(j, "十二月")
    r = ops.build(j)
    text = (tmp_path / "十二月.md").read_text(encoding="utf-8")
    assert r["path"] == str(tmp_path / "十二月.md")
    assert text.startswith("# 十二月")
    assert "| 北區 | 1234567.9 | 0.1 |" in text
    assert "**合計**" in text
    assert j["provenance"]["decimals"] == "llm"


def test_csv_and_json(tmp_path):
    j = job(tmp_path)
    ops.set_decimals(j, 0)
    ops.set_format(j, "csv")
    assert ops.preview(j).splitlines()[1] == "北區,1234568,0"
    ops.set_format(j, "json")
    assert '"區域": "北區"' in ops.preview(j)
