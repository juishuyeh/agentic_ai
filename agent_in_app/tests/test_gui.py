import json

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QWidget

from wizard.gui.app import MainWindow
from wizard.llm import KeywordDemoLLM, TracedLLM

L = Qt.MouseButton.LeftButton


def make(qtbot, tmp_path, llm=None):
    llm = llm or TracedLLM(KeywordDemoLLM(), "示範")
    w = MainWindow(llm, "LLM：測試", out_dir=str(tmp_path), sync=True)
    qtbot.addWidget(w)
    w.show()
    return w


def type_and_submit(w, qtbot, text):
    w.txt_input.setText(text)
    qtbot.mouseClick(w.btn_submit, L)


def pick(w, qtbot, text):
    b = next(b for b in w.opt_group.buttons() if b.text() == text)
    qtbot.mouseClick(b, L, pos=QPoint(8, b.height() // 2))   # 點在圓圈上：單選鈕只有圓圈和字算點到
    assert b.isChecked()
    qtbot.mouseClick(w.btn_submit, L)


def say(w, qtbot, text):
    w.txt_say.setText(text)
    qtbot.mouseClick(w.btn_say, L)


def test_one_sentence_to_confirm(qtbot, tmp_path):
    draft = {"format": "markdown", "summary": True, "decimals": 2, "title": "Q3 季報"}
    llm = TracedLLM(lambda p: json.dumps(draft), "假")
    w = make(qtbot, tmp_path, llm)
    assert "描述" in w.lbl_question.text()
    type_and_submit(w, qtbot, "給主管看的 Q3 季報，金額取兩位，最後加總")
    assert w.btn_confirm.isVisible() and w.btn_edit.isVisible()
    assert not w.txt_say.isVisible()                 # 確認頁不收用說的
    log = w.txt_log.toPlainText()
    assert "問 LLM" in log and "資料齊了" in log
    assert "（LLM）" in w.lbl_summary.text()
    assert not (tmp_path / "Q3 季報.md").exists()   # 確認前不寫檔
    qtbot.mouseClick(w.btn_confirm, L)
    assert (tmp_path / "Q3 季報.md").exists()
    assert w.lbl_question.text().startswith("已寫出")


def test_partial_description_then_buttons_and_speech(qtbot, tmp_path):
    w = make(qtbot, tmp_path)
    type_and_submit(w, qtbot, "要寫成文件，最後加總")   # 示範 LLM：markdown＋合計列
    assert "小數" in w.lbl_question.text()
    assert "還要問：小數位數、標題" in w.txt_log.toPlainText()
    say(w, qtbot, "兩位就好")
    assert w.txt_input.isVisible()
    type_and_submit(w, qtbot, "十二月報告")
    qtbot.mouseClick(w.btn_confirm, L)
    assert (tmp_path / "十二月報告.md").exists()


def test_edit_from_confirm(qtbot, tmp_path):
    w = make(qtbot, tmp_path, TracedLLM(lambda p: json.dumps({"format": "csv", "decimals": 1, "title": "t"}), "假"))
    type_and_submit(w, qtbot, "描述")
    qtbot.mouseClick(w.btn_edit, L)
    pick(w, qtbot, "小數位數")
    pick(w, qtbot, "3")
    assert w.btn_confirm.isVisible() and "小數 3 位" in w.lbl_question.text()


def test_without_llm_everything_is_asked(qtbot, tmp_path):
    w = make(qtbot, tmp_path)
    w.chk_llm.setChecked(False)
    type_and_submit(w, qtbot, "給主管看的季報")
    assert "逐題問" in w.txt_log.toPlainText()
    say(w, qtbot, "excel 那種")
    assert "看不懂" in w.lbl_error.text()
    pick(w, qtbot, "csv")
    assert "小數" in w.lbl_question.text()


def test_invalid_title_shows_error_and_stays(qtbot, tmp_path):
    w = make(qtbot, tmp_path)
    type_and_submit(w, qtbot, "")
    pick(w, qtbot, "json")
    pick(w, qtbot, "2")
    type_and_submit(w, qtbot, "a/b")
    assert "不能有這些字元" in w.lbl_error.text()
    assert w.run["node"] == "title"


def test_submit_without_choice_hints(qtbot, tmp_path):
    w = make(qtbot, tmp_path)
    type_and_submit(w, qtbot, "")
    qtbot.mouseClick(w.btn_submit, L)
    assert "先選一個選項" in w.lbl_error.text()


def test_cancel_goes_back_to_describe(qtbot, tmp_path):
    w = make(qtbot, tmp_path, TracedLLM(lambda p: json.dumps({"format": "csv", "decimals": 0, "title": "t"}), "假"))
    type_and_submit(w, qtbot, "描述")
    qtbot.mouseClick(w.btn_cancel, L)
    assert w.run["node"] == "describe" and w.job["settings"]["format"] is None
    assert not list(tmp_path.iterdir())


def test_object_names_unique_and_named(qtbot, tmp_path):
    w = make(qtbot, tmp_path)
    names = [c.objectName() for c in w.findChildren(QWidget) if c.objectName()]
    names = [n for n in names if not n.startswith("qt_")]
    assert len(names) == len(set(names))
    for c in w.findChildren(QWidget):
        if c.objectName() and not c.objectName().startswith("qt_"):
            assert c.accessibleName(), c.objectName()
