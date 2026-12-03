"""邊界：core／flow 不碰介面與網路；GUI 不直接寫狀態。"""
import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent / "wizard"
FORBIDDEN = {"tkinter", "PySide6", "PyQt5", "PyQt6", "mcp", "argparse", "openai", "anthropic",
             "litellm", "langchain", "langgraph", "urllib", "requests", "httpx"}


def imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module.split(".")[0]


def test_core_and_flow_import_no_interface_or_llm():
    bad = [(p.name, m) for d in ("core", "flow") for p in (PKG / d).rglob("*.py")
           for m in imports(p) if m in FORBIDDEN]
    assert bad == []


def test_core_and_flow_do_not_import_llm_adapter():
    for d in ("core", "flow"):
        for p in (PKG / d).rglob("*.py"):
            assert "llm import" not in p.read_text(encoding="utf-8").replace("from ..", "from "), p


def test_gui_does_not_write_state_directly():
    src = (PKG / "gui" / "app.py").read_text(encoding="utf-8")
    assert not re.search(r'job\[[^\]]+\](\[[^\]]+\])*\s*=[^=]', src)
    assert not re.search(r'run\[[^\]]+\]\s*=[^=]', src)
