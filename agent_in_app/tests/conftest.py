import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def no_file_dialogs(monkeypatch):
    """測試裡不小心開到檔案對話框會整個卡住：一被呼叫就失敗。"""
    try:
        from PySide6.QtWidgets import QFileDialog
    except ImportError:
        return

    def boom(*a, **k):
        raise AssertionError("測試不該開檔案對話框")
    for name in ("getOpenFileName", "getSaveFileName", "getExistingDirectory"):
        monkeypatch.setattr(QFileDialog, name, staticmethod(boom))
