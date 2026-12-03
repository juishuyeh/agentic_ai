"""LLM 轉接層：flow 唯一的 LLM 入口，由前端建立後注入。core／flow 不 import 這個檔。

設定來源（後面的蓋過前面的）：
1. wizard_config.json（本機設定，不進版控；格式見 wizard_config.example.json）
2. 環境變數 LLM_BASE_URL、LLM_MODEL

金鑰不寫進設定檔：設定檔只寫「金鑰放在哪個環境變數」（api_key_env），執行時才讀。
兩者都沒設定時用 KeywordDemoLLM：關鍵字對應，不是真的 LLM，只是讓人不連線也能試。
"""
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

CONFIG_PATH = Path(__file__).resolve().parent.parent / "wizard_config.json"


class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 20, extra_body: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.extra_body = model, timeout, extra_body or {}
        self._api_key = api_key          # 不放進 repr、不印出

    def __repr__(self):
        return f"OpenAICompatLLM(url={self.url!r}, model={self.model!r})"

    def __call__(self, prompt: str) -> str:
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "user", "content": prompt}], **self.extra_body}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            text = json.load(r)["choices"][0]["message"]["content"] or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # 推理模型可能夾帶思考段


class KeywordDemoLLM:
    """示範用：從 prompt 取出選項與回答，用關鍵字表對應。順序有意義：否定詞放前面。"""
    TABLE = (
        ("不用", "不要"), ("不需要", "不要"), ("免", "不要"), ("沒有", "不要"),
        ("算了", "取消"), ("先不", "取消"), ("等等", "取消"),
        ("需要", "要"), ("加", "要"), ("好", "要"),
        ("excel", "csv"), ("試算表", "csv"), ("逗號", "csv"),
        ("文件", "markdown"), ("md", "markdown"), ("筆記", "markdown"),
        ("程式", "json"), ("api", "json"),
        ("整數", "0"), ("不要小數", "0"), ("一位", "1"), ("兩位", "2"), ("二位", "2"),
        ("三位", "3"), ("四位", "4"),
        ("確定", "寫出"), ("可以", "寫出"), ("ok", "寫出"), ("好", "寫出"),
    )

    def __call__(self, prompt: str) -> str:
        opts = re.search(r"選項：(.*)", prompt)
        ans = re.search(r"<answer>(.*?)</answer>", prompt, re.S)
        if ans and "抽出報表設定" in prompt:
            return json.dumps(self.extract(ans.group(1)), ensure_ascii=False)
        if not opts or not ans:
            return "NONE"
        options = [o.strip() for o in opts.group(1).split("/")]
        text = ans.group(1).lower()
        for keyword, target in self.TABLE:
            if keyword in text and target in options:
                return target
        return "NONE"


    def extract(self, text: str) -> dict:
        """一句話 → 草案，只認得固定說法。"""
        low, d = text.lower(), {}
        for keyword, target in self.TABLE:
            if keyword in low and target in ("csv", "markdown", "json"):
                d["format"] = target
                break
        if re.search(r"(不要|不用|免|沒有).{0,3}(合計|加總|總計)", text):
            d["summary"] = False
        elif re.search(r"合計|加總|總計", text):
            d["summary"] = True
        for keyword, n in (("整數", 0), ("一位", 1), ("兩位", 2), ("二位", 2), ("三位", 3), ("四位", 4)):
            if keyword in text:
                d["decimals"] = n
                break
        if m := (re.search(r"「(.+?)」", text) or re.search(r"([A-Za-z0-9]{0,4}\s?(?:月報|季報|年報|週報))", text)):
            d["title"] = m.group(1)
        return d


class TracedLLM:
    """包一層記錄：每次呼叫的回覆、耗時、錯誤，讓畫面看得到 LLM 做了什麼。不記 prompt 以外的東西。"""

    def __init__(self, inner, name: str):
        self.inner, self.name, self.calls = inner, name, []

    def __call__(self, prompt: str) -> str:
        t = time.monotonic()
        try:
            reply = self.inner(prompt)
        except Exception as e:
            self.calls.append({"reply": None, "seconds": time.monotonic() - t, "error": f"{type(e).__name__}: {e}"})
            raise
        self.calls.append({"reply": reply, "seconds": time.monotonic() - t, "error": None})
        return reply

    def drain(self) -> list[dict]:
        out, self.calls = self.calls, []
        return out


def load_config(path: Path = CONFIG_PATH) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")).get("llm", {})
    except FileNotFoundError:
        return {}


def make_llm(env=os.environ, config_path: Path = CONFIG_PATH):
    """回傳 (llm, 給人看的說明)。llm 一律包成 TracedLLM。"""
    cfg = load_config(config_path)
    base = env.get("LLM_BASE_URL") or cfg.get("base_url")
    model = env.get("LLM_MODEL") or cfg.get("model")
    if cfg.get("enabled", True) and base and model:
        key_env = cfg.get("api_key_env", "LLM_API_KEY")
        key = env.get(key_env)
        if cfg.get("api_key_env") and not key:
            return (TracedLLM(KeywordDemoLLM(), "關鍵字示範"),
                    f"LLM：找不到環境變數 {key_env}，改用示範用關鍵字對應")
        llm = OpenAICompatLLM(base, model, key, cfg.get("timeout", 20), cfg.get("extra_body"))
        return TracedLLM(llm, model), f"LLM：{model}（{urlparse(base).hostname}）"
    return TracedLLM(KeywordDemoLLM(), "關鍵字示範"), "LLM：示範用關鍵字對應（未設定 LLM）"
