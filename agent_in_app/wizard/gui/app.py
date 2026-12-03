"""PySide6 前端：只呼叫 flow.step 與 ops，不自己改狀態。每個可操作元件有 objectName＋accessibleName。"""
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QFontDatabase, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QPlainTextEdit, QPushButton, QRadioButton, QSplitter, QVBoxLayout,
                               QWidget)

from ..core import job as jobfile
from ..core import ops
from ..core.errors import OpError
from ..flow.engine import END, step
from ..flow.report_flow import GRAPH, LABELS, QUESTIONS, SHOWN, new_run

STYLE = """
* { color: #1d2421; font-size: 14px; }
QMainWindow, QWidget#central { background: #f5f6f3; }
QLineEdit, QPlainTextEdit, QListWidget {
    background: #ffffff; border: 1px solid #c9d0ca; border-radius: 6px; padding: 4px;
    selection-background-color: #cfe5dc; selection-color: #1d2421; }
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid #1f6f5c; }
QLineEdit:disabled, QPlainTextEdit:disabled { color: #8a948e; }
QPushButton { background: #ffffff; border: 1px solid #b9c2bc; border-radius: 6px; padding: 5px 14px; }
QPushButton:hover { background: #eef3f0; }
QPushButton:focus { border: 1px solid #1f6f5c; }
QPushButton:disabled { color: #8a948e; background: #eceeeb; }
QRadioButton, QCheckBox { spacing: 8px; padding: 3px 0; }
QRadioButton::indicator { width: 14px; height: 14px; border: 1px solid #7d8a83; border-radius: 8px; background: #ffffff; }
QRadioButton::indicator:hover, QCheckBox::indicator:hover { border: 1px solid #1f6f5c; }
QRadioButton::indicator:checked {
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                stop:0 #1f6f5c, stop:0.5 #1f6f5c, stop:0.56 #ffffff, stop:1 #ffffff); }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #7d8a83; border-radius: 3px; background: #ffffff; }
QCheckBox::indicator:checked { background: #1f6f5c; border: 1px solid #1f6f5c; }
QLabel#label-llm { color: #5e6a64; }
QLabel#label-summary { border-radius: 8px; padding: 10px 14px; }
QLabel#label-summary[state="ok"] { background: #e3f0eb; }
QLabel#label-summary[state="done"] { background: #cfe8d6; }
QLabel#label-summary[state="error"] { background: #f8e4e4; }
QLabel#label-question { font-size: 19px; font-weight: 600; }
QLabel#label-error { color: #9b2c2c; }
QPushButton#btn-confirm { background: #1f6f5c; color: #ffffff; font-weight: 600; border: none; padding: 6px 20px; }
QPushButton#btn-confirm:hover { background: #185a4a; }
QListWidget::item { padding: 4px 2px; }
QListWidget::item:selected { background: #e3f0eb; }
"""


def light_palette() -> QPalette:
    """固定用淺色：不跟著系統深色模式走，避免樣式表的淺底配到系統的白字。"""
    p = QPalette()
    roles = {
        QPalette.ColorRole.Window: "#f5f6f3", QPalette.ColorRole.WindowText: "#1d2421",
        QPalette.ColorRole.Base: "#ffffff", QPalette.ColorRole.AlternateBase: "#f0f2ee",
        QPalette.ColorRole.Text: "#1d2421", QPalette.ColorRole.Button: "#ffffff",
        QPalette.ColorRole.ButtonText: "#1d2421", QPalette.ColorRole.PlaceholderText: "#8a948e",
        QPalette.ColorRole.Highlight: "#1f6f5c", QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: "#ffffff", QPalette.ColorRole.ToolTipText: "#1d2421",
    }
    for role, color in roles.items():
        p.setColor(role, QColor(color))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor("#8a948e"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor("#8a948e"))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor("#8a948e"))
    return p



def named(w, obj: str, name: str, desc: str = ""):
    w.setObjectName(obj)
    w.setAccessibleName(name)
    if desc:
        w.setAccessibleDescription(desc)
        w.setToolTip(desc)
    return w


class _Signals(QObject):
    done = Signal(object)


class _StepTask(QRunnable):
    """在背景執行 step，LLM 慢的時候畫面不會卡住。"""

    def __init__(self, fn):
        super().__init__()
        self.fn, self.signals = fn, _Signals()

    def run(self):
        try:
            self.signals.done.emit(("ok", self.fn()))
        except OpError as e:
            self.signals.done.emit(("op_error", e))
        except Exception as e:      # 程式錯誤也要回到畫面，不能讓背景執行緒默默死掉
            self.signals.done.emit(("crash", e))


class MainWindow(QMainWindow):
    def __init__(self, llm=None, llm_label: str = "LLM：未設定", out_dir: str | None = None,
                 sync: bool = False):
        super().__init__()
        self.setWindowTitle("報表設定精靈")
        self.resize(980, 680)
        self.setPalette(light_palette())
        self.setStyleSheet(STYLE)
        self.llm, self.sync, self.busy = llm, sync, False
        self._tasks = set()
        self.job, self.run = ops.new_job(out_dir), new_run()
        self.last = None

        root = QWidget()
        named(root, "central", "報表設定精靈")
        lay = QVBoxLayout(root)
        self.setCentralWidget(root)

        # 工具列
        bar = QHBoxLayout()
        self.btn_new = named(QPushButton("開新案"), "btn-new", "開新案")
        self.btn_open = named(QPushButton("開啟 job…"), "btn-open", "開啟 job")
        self.btn_save = named(QPushButton("儲存 job…"), "btn-save", "儲存 job", "Ctrl+S")
        self.btn_out = named(QPushButton("輸出資料夾…"), "btn-out-dir", "選輸出資料夾")
        for b in (self.btn_new, self.btn_open, self.btn_save, self.btn_out):
            bar.addWidget(b)
        bar.addStretch(1)
        self.lbl_llm = named(QLabel(llm_label), "label-llm", llm_label)
        self.chk_llm = named(QCheckBox("用 LLM 理解我說的話"), "check-use-llm", "用 LLM 理解我說的話",
                             "關掉時只收選項本身，流程照樣走得完")
        self.chk_llm.setChecked(llm is not None)
        self.chk_llm.setEnabled(llm is not None)
        bar.addWidget(self.lbl_llm)
        bar.addWidget(self.chk_llm)
        lay.addLayout(bar)

        # 摘要卡
        self.lbl_summary = named(QLabel(), "label-summary", "摘要")
        self.lbl_summary.setWordWrap(True)
        lay.addWidget(self.lbl_summary)

        # 左：步驟；中：問題；右：預覽
        split = QSplitter(Qt.Orientation.Horizontal)
        self.list_steps = named(QListWidget(), "list-steps", "步驟")
        self.list_steps.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        split.addWidget(self.list_steps)

        qbox = QFrame()
        qlay = QVBoxLayout(qbox)
        self.lbl_question = named(QLabel(), "label-question", "問題")
        self.lbl_question.setWordWrap(True)
        qlay.addWidget(self.lbl_question)
        self.opt_box = QWidget()
        self.opt_lay = QVBoxLayout(self.opt_box)
        self.opt_lay.setContentsMargins(0, 0, 0, 0)
        self.opt_group = QButtonGroup(self)
        qlay.addWidget(self.opt_box)
        self.txt_input = named(QLineEdit(), "input-text", "回答", "Enter = 送出")
        qlay.addWidget(self.txt_input)
        row = QHBoxLayout()
        self.btn_submit = named(QPushButton("送出"), "btn-submit", "送出")
        self.btn_confirm = named(QPushButton(), "btn-confirm", "確認")
        self.btn_edit = named(QPushButton(), "btn-edit", "修改")
        self.btn_cancel = named(QPushButton(), "btn-cancel", "取消")
        for b in (self.btn_submit, self.btn_confirm, self.btn_edit, self.btn_cancel):
            row.addWidget(b)
        row.addStretch(1)
        qlay.addLayout(row)
        self.lbl_say = QLabel("或用說的：")
        qlay.addWidget(self.lbl_say)
        say = QHBoxLayout()
        self.txt_say = named(QLineEdit(), "input-say", "用說的回答", "例如：excel 那種、兩位小數；Enter = 送出")
        self.txt_say.setPlaceholderText("例如：excel 那種、要合計、兩位小數")
        self.btn_say = named(QPushButton("送出"), "btn-say", "送出說的話")
        say.addWidget(self.txt_say)
        say.addWidget(self.btn_say)
        qlay.addLayout(say)
        self.lbl_error = named(QLabel(), "label-error", "錯誤")
        self.lbl_error.setWordWrap(True)
        qlay.addWidget(self.lbl_error)
        qlay.addStretch(1)
        split.addWidget(qbox)

        self.txt_preview = named(QPlainTextEdit(), "text-preview", "預覽")
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.txt_preview.setPlaceholderText("選了格式之後，這裡會顯示將寫出的內容")
        split.addWidget(self.txt_preview)
        split.setSizes([150, 450, 380])
        lay.addWidget(split, 1)

        self.txt_log = named(QPlainTextEdit(), "text-messages", "訊息")
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(130)
        lay.addWidget(self.txt_log)

        # 事件：clicked 會帶 bool，有參數的一律包 lambda
        self.btn_new.clicked.connect(lambda: self.new_case())
        self.btn_open.clicked.connect(lambda: self.open_job())
        self.btn_save.clicked.connect(lambda: self.save_job())
        self.btn_out.clicked.connect(lambda: self.pick_out_dir())
        self.btn_submit.clicked.connect(lambda: self.submit_selected())
        self.txt_input.returnPressed.connect(lambda: self.submit_selected())
        self.btn_confirm.clicked.connect(lambda: self.answer(self.btn_confirm.text()))
        self.btn_edit.clicked.connect(lambda: self.answer(self.btn_edit.text()))
        self.btn_cancel.clicked.connect(lambda: self.answer(self.btn_cancel.text()))
        self.btn_say.clicked.connect(lambda: self.submit_say())
        self.txt_say.returnPressed.connect(lambda: self.submit_say())
        QShortcut(QKeySequence.StandardKey.Save, self, activated=lambda: self.save_job())

        self.answer(None)

    # ---- 呼叫 flow ---------------------------------------------------------
    def answer(self, text):
        if self.busy:
            return
        if text is not None:
            self.log(f"你：{text}" if text.strip() else "你：（留空，逐題回答）")
        self._before = (dict(self.job["settings"]), dict(self.job["provenance"]))
        llm = self.llm if self.chk_llm.isChecked() else None
        fn = lambda: step(GRAPH, self.job, self.run, text, llm)
        if self.sync:                   # 同步模式：給測試用
            try:
                self.on_result(("ok", fn()))
            except OpError as e:
                self.on_result(("op_error", e))
            return
        self.set_busy(True)
        task = _StepTask(fn)
        task.signals.done.connect(self.on_result)
        self._tasks.add(task)
        task.signals.done.connect(lambda _r, t=task: self._tasks.discard(t))
        QThreadPool.globalInstance().start(task)

    def on_result(self, result):
        self.set_busy(False)
        kind, value = result
        for c in (self.llm.drain() if hasattr(self.llm, "drain") else []):
            took = f"{c['seconds']:.1f} 秒"
            if c["error"]:
                self.log(f"  … 問 LLM（{self.llm.name}）失敗：{c['error']}（{took}），改成只收選項")
            else:
                reply = " ".join(str(c["reply"]).split())        # 多行 JSON 壓成一行
                self.log(f"  … 問 LLM（{self.llm.name}），回：{reply}（{took}）")
        if kind == "ok":
            self.last = value
            if value.get("status") == "done":
                self.log(f"✓ 已寫出 {self.job['output']}")
            if value.get("error"):
                self.log(f"✗ {value['error']['message']}")
            else:
                self.log_changes()
                self.log_draft(value.get("applied"))
        elif kind == "op_error":
            self.last = {"status": "error", "error": {"code": value.code, "message": value.message}}
            self.log(f"✗ {value.code}：{value.message}")
        else:
            self.last = {"status": "error", "error": {"code": "CRASH", "message": repr(value)}}
            self.log(f"✗ 程式錯誤：{value!r}")
        self.refresh()

    # ---- 使用者動作 ---------------------------------------------------------
    def submit_selected(self):
        q = (self.last or {}).get("ask") or {}
        if q.get("kind") == "text":
            self.answer(self.txt_input.text())
            return
        b = self.opt_group.checkedButton()
        if b is None:
            self.lbl_error.setText("✗ 先選一個選項，或在下面用說的")
            return
        self.answer(b.text())

    def submit_say(self):
        text = self.txt_say.text().strip()
        if text:
            self.txt_say.clear()
            self.answer(text)

    def new_case(self):
        self.job, self.run = ops.new_job(self.job["settings"]["out_dir"]), new_run()
        self.txt_log.clear()
        self.answer(None)

    def save_job(self):
        path, _ = QFileDialog.getSaveFileName(self, "儲存 job", "report.job.json", "job (*.json)")
        if path:
            jobfile.save(path, self.job, self.run)
            self.log(f"已儲存到 {path}，下次開啟會從「{LABELS.get(self.run['node'], '完成')}」繼續")

    def open_job(self):
        path, _ = QFileDialog.getOpenFileName(self, "開啟 job", "", "job (*.json)")
        if path:
            self.load_job(path)

    def load_job(self, path: str):
        try:
            self.job, self.run = jobfile.load(path)
        except OpError as e:
            self.log(f"✗ {e.code}：{e.message}")
            return
        self.log(f"已開啟 {path}")
        self.answer(None)

    def pick_out_dir(self):
        path = QFileDialog.getExistingDirectory(self, "輸出資料夾", self.job["settings"]["out_dir"])
        if path:
            self.set_out_dir(path)

    def set_out_dir(self, path: str):
        try:
            ops.set_out_dir(self.job, path)
        except OpError as e:
            self.log(f"✗ {e.message}")
        self.answer(None)       # 重新取目前的問題，確認頁的路徑會跟著更新

    # ---- 畫面 ---------------------------------------------------------------
    def log_changes(self):
        s, prov = self.job["settings"], self.job["provenance"]
        names = {"format": "格式", "summary": "合計列", "decimals": "小數位數", "title": "標題"}
        for k, label in names.items():
            before_s, before_p = getattr(self, "_before", ({}, {}))
            if prov.get(k) not in ("user", "llm"):
                continue                    # 重來時欄位回到預設，不算誰給的值
            if s.get(k) != before_s.get(k) or prov.get(k) != before_p.get(k):
                how = "LLM 對應" if prov.get(k) == "llm" else "你給的"
                v = ("要" if s[k] else "不要") if isinstance(s[k], bool) else s[k]
                self.log(f"  → {label}＝{v}（{how}）")

    def log_draft(self, applied):
        if not isinstance(applied, dict) or "rejected" not in applied:
            return                          # 不是草案步驟
        for key, why in applied["rejected"].items():
            self.log(f"  ✗ 草案的{LABELS.get(key, key)}不合法，略過：{why}")
        if applied["ignored"]:
            self.log(f"  · 草案裡不認得的欄位，略過：{'、'.join(applied['ignored'])}")
        if self.job.get("description") and not applied["applied"]:
            self.log("  · 沒從描述裡抽出設定，改成逐題問")
        missing = [LABELS[k] for k in ops.missing_fields(self.job)]
        self.log(f"  草案完成，還要問：{'、'.join(missing)}" if missing else "  草案完成，資料齊了，請確認")

    def log(self, text: str):
        self.txt_log.appendPlainText(text)

    def set_busy(self, on: bool):
        self.busy = on
        for w in (self.btn_submit, self.btn_confirm, self.btn_edit, self.btn_cancel, self.btn_say, self.txt_say,
                  self.txt_input, self.opt_box, self.btn_open, self.btn_new):
            w.setEnabled(not on)
        if on:
            self.lbl_error.setText("… 處理中")

    def refresh(self):
        r = self.last or {}
        q = r.get("ask") or {}
        kind = q.get("kind")
        done = self.run["node"] == END

        # 問題
        if done:
            text = f"已寫出 {self.job['output']}"
        elif r.get("status") == "error" and not q:
            text = "流程停住了，請看下方訊息；可以開新案重來"
        else:
            text = q.get("prompt", "")
        self.lbl_question.setText(text)
        self.lbl_question.setAccessibleName(f"問題：{text}")
        err = (r.get("error") or {}).get("message", "") if not done else ""
        self.lbl_error.setText(f"✗ {err}" if err else "")
        self.lbl_error.setAccessibleName(f"錯誤：{err}" if err else "錯誤：無")

        # 選項按鈕組：每次依問題重建
        for b in self.opt_group.buttons():
            self.opt_group.removeButton(b)
            self.opt_lay.removeWidget(b)
            b.hide()
            b.deleteLater()
        if kind == "choice":
            for i, opt in enumerate(q["options"]):
                rb = named(QRadioButton(opt), f"opt-{i}", opt)
                self.opt_group.addButton(rb)
                self.opt_lay.addWidget(rb)
        self.opt_box.setVisible(kind == "choice")
        self.txt_input.setVisible(kind == "text")
        if kind == "text":
            self.txt_input.clear()
            self.txt_input.setPlaceholderText(
                "例如：給主管看的 Q3 季報，金額取兩位，最後加總" if self.run["node"] == "describe" else "")
            self.txt_input.setFocus()
        self.btn_submit.setVisible(kind in ("choice", "text"))
        is_confirm = kind == "confirm"
        self.btn_confirm.setVisible(is_confirm)
        self.btn_edit.setVisible(is_confirm)
        self.btn_cancel.setVisible(is_confirm)
        if is_confirm:
            self.btn_confirm.setText(q["options"][0])
            self.btn_confirm.setAccessibleName(q["options"][0])
            for b, text in zip((self.btn_edit, self.btn_cancel), q["options"][1:]):
                b.setText(text)
                b.setAccessibleName(text)
        can_say = kind == "choice"          # 確認頁只收按鈕，不經 LLM 解讀
        for w in (self.lbl_say, self.txt_say, self.btn_say):
            w.setVisible(can_say)

        # 步驟清單
        self.list_steps.clear()
        prov = self.job["provenance"]
        for name in SHOWN:
            if name == "summary" and self.job["settings"]["format"] not in (None, "markdown"):
                continue                    # 不是 markdown 就沒有合計列這一題
            if done or name == self.run["node"]:
                mark = "✓" if done else "▶"
            elif name in QUESTIONS:
                mark = "✓" if prov.get(name) in ("user", "llm") else "·"
            elif name == "describe":
                mark = "✓"
            else:
                mark = "·"
            item = QListWidgetItem(f"{mark} {LABELS[name]}")
            item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{LABELS[name]}：" +
                         {"▶": "目前", "✓": "完成", "·": "未到"}[mark])
            self.list_steps.addItem(item)

        # 摘要卡與預覽
        s, prov = self.job["settings"], self.job["provenance"]
        missing = set(ops.missing_fields(self.job))
        tag = lambda k: "（LLM）" if prov.get(k) == "llm" else ("（待問）" if k in missing else "")
        bits = [f"格式：{s['format'] or '未選'}{tag('format')}"]
        if s["format"] == "markdown":
            bits.append(f"合計列：{'要' if s['summary'] else '不要'}{tag('summary')}")
        bits += [f"小數：{s['decimals']} 位{tag('decimals')}", f"標題：{s['title']}{tag('title')}",
                 f"輸出：{s['out_dir']}"]
        summary = " · ".join(bits)
        state = "done" if done else ("error" if err else "ok")
        self.lbl_summary.setText(("✓ " if done else "✗ " if err else "") + summary)
        self.lbl_summary.setAccessibleName(f"摘要：{summary}")
        self.lbl_summary.setProperty("state", state)
        self.lbl_summary.style().unpolish(self.lbl_summary)
        self.lbl_summary.style().polish(self.lbl_summary)
        self.txt_preview.setPlainText(ops.preview(self.job))


def main():
    from ..llm import make_llm
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)   # macOS 深色模式下也維持淺色
    app.setPalette(light_palette())
    llm, label = make_llm()
    w = MainWindow(llm, label)
    w.show()
    return app.exec()
