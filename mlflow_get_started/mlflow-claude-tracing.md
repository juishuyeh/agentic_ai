# 把 AI coding agent 對話送進 MLflow Tracing — 設定指引

讓各家 AI coding agent 的對話自動匯出成 MLflow trace(含 input/output、token 用量、
tool/LLM span tree),**全部統一進同一個 experiment 15**。

| 工具 | 整合方式 | 狀態 |
|---|---|---|
| **Claude Code** | 官方 `@mlflow/claude-code` plugin(`Stop` hook) | ✅ 可用 |
| **opencode** | 官方 `@mlflow/opencode` plugin(`session.idle`)+ 本 repo 的聚合 patch | ✅ 可用(需 patch) |
| **codex** | 原生 OTEL 只吐 **logs**,MLflow 只收 **traces** → 不相容 | ⛔ 跳過(見下節) |
| **pi** | `pi-otel` 擴充能送 OTLP trace,但語意對不上 MLflow(欄位 null) | ⛔ 跳過(見下節) |

本機驗證環境:MLflow server 在 `http://localhost:5001`,experiment **15**
(本機名 `claude-code-tracing`;放多工具後可改成中性名如 `code-tracing`)。

> 各工具機制不同,**設定方式也不同**——下面分節說明,每節都是「從零到能用」的步驟。

---

## 運作原理(先懂這個再設定)

1. **plugin 提供一個 `Stop` hook**(`bundle/stop.cjs`)。Claude Code 每個 session
   **結束(exit)時**觸發,把整段對話打包成一筆 trace 上傳。
2. **三個環境變數**控制行為,寫在 `.claude/settings.json` 的 `env` 區塊:
   - `MLFLOW_CLAUDE_TRACING_ENABLED` — 開關
   - `MLFLOW_TRACKING_URI` — MLflow server 位址
   - `MLFLOW_EXPERIMENT_ID` — 要寫進哪個 experiment

> ⚠️ **trace 只在 session 結束時匯出**,對話進行中 MLflow 上看不到是正常的。

> ⚠️ **shell 層的 `MLFLOW_*` 環境變數會「覆蓋」settings.json**。若 fish/bash 有
> `set -gx MLFLOW_EXPERIMENT_ID ...`,它會蓋掉設定檔 → trace 跑到錯的 experiment。

---

## 設定步驟(方法 A:官方 plugin,推薦)

不需要本機安裝 Python 版 mlflow,plugin 自帶 TypeScript runtime。

### 1. 加 marketplace 並安裝 plugin(在終端機,不是在 Claude Code 裡)

```bash
claude plugin marketplace add mlflow/mlflow --sparse .claude-plugin
claude plugin install mlflow-tracing@mlflow-plugins
```

### 2. 跑 setup CLP 寫入設定

plugin 內建 CLI `mlflow-claude-code`(路徑在 plugin cache 下的 `bundle/cli.cjs`)。
**必填**:scope、tracking-uri、experiment,工具刻意不給預設值。

```bash
CLI=~/.claude/plugins/cache/mlflow-plugins/mlflow-tracing/0.2.0/bundle/cli.cjs

# user scope(所有 repo 都 trace)— 本專案採用這個
node $CLI setup --user \
  --tracking-uri http://localhost:5001 \
  --experiment-id 15

# 或 project scope(只這個 repo,寫進 ./.claude/settings.json)
node $CLI setup --project \
  --tracking-uri http://localhost:5001 \
  --experiment-id 15
```

> 也可用 `--experiment-name claude-code-tracing` 取代 `--experiment-id`(沒有就建立)。
> 在 Claude Code 裡也能跑互動式精靈 `/mlflow-tracing:setup`,效果相同。

寫完後 `~/.claude/settings.json` 會出現:

```json
{
  "env": {
    "MLFLOW_CLAUDE_TRACING_ENABLED": "true",
    "MLFLOW_TRACKING_URI": "http://localhost:5001",
    "MLFLOW_EXPERIMENT_ID": "15"
  }
}
```

### 3. 重啟 Claude Code

plugin 的 `Stop` hook **要重啟後才註冊生效**。`/exit` 後重新進入。

### 4. 驗證設定

```bash
node $CLI status
# 預期:Enabled: true / URI: http://localhost:5001 / Experiment ID: 15
```

---

## 驗證 trace 真的有進 experiment

開一次對話 → `exit` → 查 MLflow server。MLflow 3.x 的 trace search API 需要
`locations` 參數:

```bash
curl -s -X POST http://localhost:5001/api/3.0/mlflow/traces/search \
  -H 'Content-Type: application/json' \
  -d '{
        "locations":[{"type":"MLFLOW_EXPERIMENT","mlflow_experiment":{"experiment_id":"15"}}],
        "max_results":10,
        "order_by":["timestamp_ms DESC"]
      }'
```

回傳每筆 trace 會帶 `trace_metadata`:`mlflow.traceInputs`、`mlflow.traceOutputs`、
`mlflow.trace.tokenUsage`、`mlflow.trace.working_directory`、`mlflow.claude_code_version`
等。或直接開 Web UI:`http://localhost:5001` → experiment `claude-code-tracing` (15)。

---

## 連到公網 MLflow + nginx 基本認證(讓多台電腦上傳)

情境:MLflow 放上公網 `https://mlflow.example.com`,前面用 **nginx basic auth**
(`auth_basic` + `.htpasswd`)保護,讓不同電腦的 Claude Code 都能把 trace 上傳到同一台。
(本機這台維持連 `localhost:5001`;以下是給**其他電腦**的設定。)

### 不用改程式碼

plugin 的上傳器 `stop.cjs` 本來就支援認證,優先序如下:

```js
const username = process.env.MLFLOW_TRACKING_USERNAME;
const password = process.env.MLFLOW_TRACKING_PASSWORD;
const token    = process.env.MLFLOW_TRACKING_TOKEN;
if (username && password) {
  // → Authorization: Basic base64("user:pass")   ← 對應 nginx basic auth
  authHeader = "Basic " + Buffer.from(`${username}:${password}`).toString("base64");
} else if (token) {
  // → Authorization: Bearer <token>
}
```

nginx basic auth 用 **`USERNAME` + `PASSWORD`** 那組即可。

### ⚠️ 兩個必懂的差異

1. **experiment 要用「名稱」不要用 ID**:公網那台是**獨立的資料庫**(llm_proxy 裡的
   postgres),experiment ID 跟你 `localhost:5001` 的**不一樣**。本機的 ID 15 在公網
   不存在。一律用 `--experiment-name claude-code-tracing`(不存在會自動建立)。
2. **`/health` 不需認證、其餘都要**:nginx 設定把 `/health` `auth_basic off`,其他
   路徑(含 `/api/...` 上傳端點)都回 401。所以帳密一定要設對,否則 trace 靜默失敗。

### 每台電腦的設定步驟

```bash
# 1. 裝 plugin(提供 Stop hook)
claude plugin marketplace add mlflow/mlflow --sparse .claude-plugin
claude plugin install mlflow-tracing@mlflow-plugins

# 2. 帳密放 shell secrets,不要進 repo / 不要進會同步的 settings.json
#    fish:在 ~/.config/fish/conf.d/secrets.fish 加(bash/zsh 用 export):
set -gx MLFLOW_TRACKING_USERNAME '<你的帳號>'
set -gx MLFLOW_TRACKING_PASSWORD '你的 htpasswd 密碼'

# 3. 非機密(URI / experiment 名 / 開關)寫進 ~/.claude/settings.json
#    先讓步驟 2 的帳密 env 生效(重開 shell 或 source),再跑 setup
#    ——setup 會打公網 API 解析/建立 experiment,沒帳密會 401
CLI=~/.claude/plugins/cache/mlflow-plugins/mlflow-tracing/0.2.0/bundle/cli.cjs
node $CLI setup --user \
  --tracking-uri https://mlflow.example.com \
  --experiment-name claude-code-tracing

# 4. 重啟 Claude Code,再驗證
node $CLI status
```

設定後 `~/.claude/settings.json` 的 `env` 區塊(帳密**不在**這裡,留在 shell):

```json
{
  "env": {
    "MLFLOW_CLAUDE_TRACING_ENABLED": "true",
    "MLFLOW_TRACKING_URI": "https://mlflow.example.com",
    "MLFLOW_EXPERIMENT_NAME": "claude-code-tracing"
  }
}
```

> **不想讓 `setup` 連線**也行:手動把上面三行寫進 `settings.json` 的 `env`,帳密留在
> shell。Stop hook(session 結束時)會繼承啟動 shell 的 env,自己帶帳密上傳。

### 為什麼帳密放 shell、其餘放 settings.json

- `settings.json` 可能被同步 / 不小心 commit;密碼放這會外洩。
- shell secrets 檔(`.htpasswd`、`secrets.fish`)本來就在 `.gitignore`,各機自己保管。
- Stop hook 是 Claude Code 的子行程,**繼承啟動它的 shell 的環境變數**,所以 shell 設
  的帳密拿得到。

### 驗證公網有收到(任一台)

```bash
# /health 不需認證,先確認連得到
curl -s -o /dev/null -w "%{http_code}\n" https://mlflow.example.com/health   # 期望 200

# 帶 basic auth 查 experiment 的 trace(注意:用名稱查到 id 再查 trace)
curl -s -u '<你的帳號>:<你的密碼>' -X POST \
  https://mlflow.example.com/api/3.0/mlflow/traces/search \
  -H 'Content-Type: application/json' \
  -d '{"locations":[{"type":"MLFLOW_EXPERIMENT","mlflow_experiment":{"experiment_id":"<該名稱的id>"}}],"max_results":10,"order_by":["timestamp_ms DESC"]}'
```

或直接開 `https://mlflow.example.com`(瀏覽器會跳 basic auth)→ experiment
`claude-code-tracing`。

### nginx 端注意事項

- `client_max_body_size` 要夠大(llm_proxy 的 `nginx.conf` 設 `100M`),trace artifact
  較大時才不會被擋。
- proxy timeout(`proxy_read_timeout` 等)別設太短;Stop hook 上傳逾時 trace 會掉。
- 憑證要是有效的 TLS(Let's Encrypt 等);uploader **不支援**略過憑證驗證
  (沒有 `MLFLOW_TRACKING_INSECURE_TLS`),自簽憑證會連不上。

---

## opencode 設定(從零開始,進同一個 experiment 15)

opencode 用的是**另一顆**原生 plugin `@mlflow/opencode`,機制跟 Claude Code 不同:
它**監聽 `session.idle` 事件**(每輪對話完成時),用 `@mlflow/core` SDK 直接建立
trace。沒有 enable 旗標,也**不吃 experiment「名稱」,只吃 `MLFLOW_EXPERIMENT_ID`**。

### 步驟 1:在 opencode.json 掛上 plugin

`~/.config/opencode/opencode.json` 的 `plugin` 陣列加入 `@mlflow/opencode`:

```json
{
  "plugin": ["@mlflow/opencode"]
}
```

opencode 啟動時會自動把它下載到 `~/.cache/opencode/packages/`。

### 步驟 2:設環境變數(放 shell,不是 settings 檔)

opencode plugin 從 **process env** 讀設定(不像 Claude 有 settings.json 注入),
所以寫進 `~/.config/fish/conf.d/secrets.fish`(bash/zsh 用 `export`):

```fish
# mlflow
set -gx MLFLOW_TRACKING_URI http://localhost:5001
set -gx MLFLOW_EXPERIMENT_ID 15
```

> - 只認 `MLFLOW_EXPERIMENT_ID`(數字),**不認 `MLFLOW_EXPERIMENT_NAME`**。
> - **沒有 enable 旗標**——有設這兩個就會啟用。
> - 這組 env 對 Claude Code plugin 也通用(都指 15、不再衝突);但因為是全域,務必
>   確定**所有工具都該進 15**,否則會像之前 `=16` 那樣互相劫持(見踩坑 #2)。

### 步驟 3:確認對話模型在 proxy 是活的(最常見的「沒反應」主因)

plugin **只在 `session.idle`(一輪對話完成)才匯出**。若 opencode 的預設模型在你的
LiteLLM proxy 沒有可用 deployment,對話直接失敗 → 永遠不會 idle → **完全沒有 trace**
(而且 plugin 預設靜音,你什麼都看不到)。先確認模型都在清單裡:

```bash
# 注意:llm_proxy 禁止打 :4000/health(會載入全部模型吃爆記憶體),用 /v1/models
curl -s http://localhost:4000/v1/models -H "Authorization: Bearer <你的key>" \
  | python3 -c "import sys,json;print('\n'.join(m['id'] for m in json.load(sys.stdin)['data']))"
```

對照 `opencode.json` 的 `"model"` 與標題小模型(title agent)是否都在清單。
本機踩過:預設 `minimax/MiniMax-M2.7`(proxy 只到 `minimax-m2.5`)、標題模型
`copilot/claude-haiku-4.5`(實際是 `github_copilot/claude-haiku-4.5`,名字對不上)。

### 步驟 4:套用 session 聚合 patch(否則不會聚合成 Chat Session)

`@mlflow/opencode` 0.2.0-rc.1 有 bug,trace 會缺 `mlflow.trace.session` → MLflow 的
**Chat Sessions** 分不了組(根因見踩坑 #5)。跑本 repo 附的腳本修正:

```bash
python3 patch-mlflow-opencode.py          # 套用(idempotent,自動備份 .orig)
python3 patch-mlflow-opencode.py --check  # 只檢查狀態(exit 0=已修, 1=待修)
```

> plugin 重裝/更新後 patch 會被蓋回壞版,**重跑這個腳本即可**。

### 步驟 5:重啟 opencode、驗證

opencode 是**啟動時**載入 plugin 與 env,所以改完 env / 套完 patch 要**重開 opencode**
(像 Claude Code 重啟一樣)。最快用 headless 驗證:

```fish
cd /tmp
env MLFLOW_OPENCODE_DEBUG=true opencode run --print-logs \
  -m litellm_proxy/openai/gpt-5.4 "say hi" 2>&1 | grep '\[mlflow\]'
```

看到 `[mlflow] Created trace: tr-...` 且**沒有** `Failed to update trace metadata`
就對了。再確認 trace 帶了 session:

```bash
curl -s -X POST http://localhost:5001/api/3.0/mlflow/traces/search \
  -H 'Content-Type: application/json' \
  -d '{"locations":[{"type":"MLFLOW_EXPERIMENT","mlflow_experiment":{"experiment_id":"15"}}],"max_results":1,"order_by":["timestamp_ms DESC"]}' \
  | python3 -c "import sys,json;m=json.load(sys.stdin)['traces'][0]['trace_metadata'];print('session=',m.get('mlflow.trace.session'),'user=',m.get('mlflow.trace.user'))"
```

`session=ses_...` 有值 → 同一個 opencode session 的多輪就會在 MLflow 聚合成一個
Chat Session。

### 開 DEBUG 看 plugin log

plugin 預設**完全靜音**(避免干擾 TUI),所以成功/失敗都看不到。要 debug 就設
`MLFLOW_OPENCODE_DEBUG=true`;TUI 模式下這些 log 會進
`~/.local/share/opencode/log/opencode.log`,headless 則配 `--print-logs` 直接看 stderr。

---

## codex(目前跳過,原因記錄)

**結論:codex 無法用原生機制進 MLflow exp 15,已決定先跳過。**

根因是訊號型別不相容:

| | 實際情況 |
|---|---|
| codex 0.140 的 OTEL 輸出 | **只有 structured LOG events**(OpenAI 官方文件明寫 *not traces or spans*);`[otel]` 的 exporter 是送到 `/v1/logs` |
| MLflow 的 OTLP 接收端點 | **只有 `/v1/traces`**(spans)。實測 `/v1/logs`、`/v1/metrics` 都是 **404** |

所以 codex 吐 logs、MLflow 只收 traces,對接不起來。(Claude/opencode 能進是因為有原生
plugin 直接用 SDK 建 span,不走 OTLP。)

**當時評估過、但沒採用的替代路**(日後若要做可參考):

1. **走 LiteLLM proxy**:把 codex `model_provider` 改道 `http://localhost:4000/v1`,靠
   proxy 的 `success_callback:["mlflow"]` 幫每次 LLM call 建 trace,proxy 的
   `MLFLOW_EXPERIMENT_NAME` 指到 15。代價:① 只有 per-call trace、非 codex 的 agent/
   tool span;② codex 從 ChatGPT 訂閱登入改成走 proxy 金鑰/模型(成本、額度、行為會變);
   ③ proxy 是全域單一 experiment,opencode 經 proxy 的呼叫會一起記進 15、與 opencode
   plugin 的 trace 重複。
2. **codex logs 送真正吃 logs 的後端**(SigNoz / Grafana Loki / Jaeger):這才是 log 型
   遙測的正解,但就不在 MLflow exp 15 裡、跟其他工具分開看。

**何時可重評**:MLflow 若新增 `/v1/logs` OTLP 接收,或 codex 開始吐真正的 trace spans
(關注 [openai/codex#12913](https://github.com/openai/codex/issues/12913) 一帶的 OTEL
進展),屆時可改用原生路。

---

## pi(目前跳過,原因記錄)

**結論:pi 的 trace 進得了 MLflow,但 MLflow 的 GenAI 欄位全是 null,投入/回報太差,已決定先跳過。**

pi(`@earendil-works/pi-coding-agent`)無原生 MLflow/OTEL。社群有 OTEL 擴充
**`pi-otel`**([devkade/pi-opentelemetry](https://github.com/devkade/pi-opentelemetry)),
安裝 + 設 OTEL env 後**確實會送 OTLP trace 進 exp 15**(pi 顯示 `otel active`,trace 也
是 state OK、有 execution time)。

### 但欄位全 null —— 根因是語意對不上

`pi-otel` 用自己的 `pi.*` 命名空間,MLflow 的 OTLP 對應表只認別的 key:

| MLflow 欄位 | MLflow 讀的 key | pi-otel 送的 |
|---|---|---|
| Session | `session.id` → `mlflow.trace.session` | `pi.session.id` ❌ |
| Request / Response | `gen_ai.input.messages` / `gen_ai.output.messages` | input 在 `pi.*` span **event**、且預設被 redact ❌ |
| Tokens | `gen_ai.usage.input_tokens` / `output_tokens` | token 走 **metrics**,沒放 span attribute ❌ |

所以 span 樹、timing 都進得來,但 Request/Response/Session/Tokens 一律 null。
**這是設計目標不同**:pi-otel 是給通用 OTEL dashboard(Jaeger / .NET Aspire / Grafana)
用的,不是為 MLflow GenAI 語意。光調 `OTEL_PRIVACY_PROFILE` 解 redaction 沒用,key 名
根本不對。讀過原始碼:input / tool io / token usage 有抓(在 `pi.*` / metrics),但
**assistant 回應文字沒當 span 資料存**,要補也補不齊。

### 評估過、未採用的三條路

| 選項 | 做法 | 結果 | 成本 |
|---|---|---|---|
| A. 接受現狀 | 不動 | trace 進 15,點開可看 `pi.session→turn→tool` 樹+timing,欄位 null | 0 |
| B. patch pi-otel | 改原始碼補送 `session.id`+`gen_ai.input.messages`+`gen_ai.usage.*` | Session/Request/Tokens 會亮,**Response 仍可能 null**;改第三方多檔、更新會被蓋、要關 redaction 送全文 | 高、脆弱 |
| C. 指去 Jaeger 等 | OTLP endpoint 改指原生後端 | pi 在 Jaeger 完整漂亮,但不在 MLflow、與其他工具分開看 | 低 |

pi 是四工具裡最 niche 的,故選擇**跳過**(等同選項 A 的精神:不為它額外投工)。

### 清理提醒(若要徹底移除 pi 對 MLflow 的影響)

目前狀態:`pi-otel` 已安裝、`secrets.fish` 的 `OTEL_EXPORTER_OTLP_*` 指向
`http://localhost:5001/v1/traces`。**維持現狀的話,pi 每次對話仍會往 exp 15 丟欄位 null
的 trace(會有雜訊)**。三種收法擇一:

- **留著**:接受 exp 15 多一些 pi 的 null 欄位 trace。
- **改指 Jaeger**(選項 C):把 `secrets.fish` 的 `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
  改成 Jaeger/Aspire 的 endpoint,pi trace 就不進 MLflow 了。
- **完全停掉**:`pi remove git:github.com/devkade/pi-opentelemetry`(或從 pi settings
  移除),並把 `secrets.fish` 那兩行 `OTEL_EXPORTER_OTLP_*` 拿掉。

### 何時可重評

`pi-otel` 哪天改用 `gen_ai.*` / `session.id` 標準語意,或出現專為 MLflow 寫的 pi 擴充,
即可無痛接上(屆時就跟 opencode 一樣是 plugin 直送)。

---

## Claude Desktop(無對應機制,已查證)

**結論:Claude Desktop(GUI app)沒有把對話送進 MLflow 的等價機制,已跳過。**

我們所有方式底層都依賴 **Claude Code(CLI)專有的 hook / plugin 基礎設施**;Claude
Desktop 沒有這層:

| 機制 | 依賴 | Desktop |
|---|---|---|
| `@mlflow/claude-code` plugin | Claude Code `Stop` hook + `.claude/settings.json` env 注入 | ❌ 無 hook 系統 |
| `mlflow autolog claude` | 同上 | ❌ |
| `CLAUDE_CODE_ENABLE_TELEMETRY`(OTEL) | Claude Code 遙測開關 | ❌ Desktop 無此設定 |

Claude Desktop 支援 **MCP server**,但**沒有 hook 生命週期事件**(SessionStart / Stop /
SessionEnd / PreToolUse… 都是 Claude Code 的),也沒有 settings.json env 區塊;且對話直接
走 Anthropic 伺服器,**無法像 opencode/pi 那樣導去 LiteLLM proxy 攔截**。所以對話 / LLM
turn 這層在 Desktop 沒有切入點。

**唯一沾邊**:自己寫的 MCP server 內部做 instrumentation,可記 MCP **工具呼叫**(輸入輸
出、耗時),但不含對話本身 / prompt / response / token,且只有用到該工具才有資料。

**想要桌面端 trace 的實務替代**:① 用 Claude Code(CLI,就是本指引這套);② 自己寫的
app 用 **Claude Agent SDK** + `@mlflow/claude-code` 的 `createTracedQuery` 包 `query()`,
產生跟 CLI 一樣的 span tree。Desktop 本身則等 Anthropic 日後補 hook / 遙測。

---

## 方法 B(備選):mlflow Python CLI

需要 `mlflow >= 3.4`:

```bash
pip install 'mlflow>=3.4'
mlflow autolog claude -d /path/to/project   # 寫該 repo 的 .claude/settings.json
mlflow autolog claude --status
mlflow autolog claude --disable
```

---

## 常用操作

| 動作 | 指令 |
|---|---|
| (Claude)查狀態 | `node $CLI status` |
| (Claude)改 experiment / URI | 重跑 `node $CLI setup --user ...` |
| (Claude)臨時關閉(單次啟動) | fish: `set -x MLFLOW_CLAUDE_TRACING_ENABLED false` 後再開 claude |
| (Claude)永久關閉 | 把 settings.json 的 `MLFLOW_CLAUDE_TRACING_ENABLED` 改 `"false"` |
| (opencode)套/檢查聚合 patch | `python3 patch-mlflow-opencode.py` / `--check` |
| (opencode)看 plugin log | 設 `MLFLOW_OPENCODE_DEBUG=true`,headless 加 `--print-logs` |
| (opencode)關閉 | 把 shell 的 `MLFLOW_TRACKING_URI` / `MLFLOW_EXPERIMENT_ID` 拿掉再重開 |
| 查某 experiment 最新 trace | `POST /api/3.0/mlflow/traces/search` 帶 `locations`(見上方範例) |

---

## 踩雷紀錄(本機實際遇到的)

### Claude Code / 通用

1. **「已經設好了」其實沒生效**:env 變數只存在於對話 transcript,從沒寫進任何
   生效中的 settings 檔,且 plugin 沒裝。→ 一定要 `node $CLI status` 確認。
2. **experiment 被別的工具劫持**:fish `conf.d/secrets.fish` 全域 export
   `MLFLOW_EXPERIMENT_ID 16`(那是 `opencode-tracing`),覆蓋了 settings.json 的 15。
   → 要嘛全域只設一個大家都該進的 ID(本指引就是全部進 15);要嘛別設全域、讓各工具
   各自指定。**最忌「全域設了一個值,卻有工具不該用那個值」**。
3. **裝 plugin 當下不生效**:`Stop` hook 要**重啟 Claude Code** 才註冊。
4. **trace search API 報缺 `locations`**:MLflow 3.x 改用 `locations` 陣列,
   不是舊的 `experiment_ids`;`/api/2.0/.../traces/search` 會回 405,要用 `/api/3.0`。

### opencode

1. **trace 不聚合成 Chat Session(plugin bug)**:`@mlflow/opencode` 0.2.0-rc.1 呼叫
   `core_1.InMemoryTraceManager.getInstance()`,但 `@mlflow/core` 0.2.0 的**根模組
   已不再 export `InMemoryTraceManager`**(`require('@mlflow/core').InMemoryTraceManager`
   是 `undefined`)→ 一丟錯就跳過設定 metadata 的整段,`mlflow.trace.session` 沒寫進去
   → MLflow 分不了組。連它用的 `TraceMetadataKey.TRACE_SESSION` 也是 undefined。
   - **為何 Claude Code 沒事**:`@mlflow/claude-code` 0.2.0 是**整包 bundle**(自帶
     `InMemoryTraceManager`),不受 `@mlflow/core` 版本錯位影響;opencode 是 runtime 才
     `require('@mlflow/core')`,所以撞上。
   - **npm 上只有 0.2.0-rc.1 一個版本**(2026-03-13 後沒更新),沒有新版可換。
   - **修法**:跑 `python3 patch-mlflow-opencode.py`——把 `InMemoryTraceManager` 改從
     真正所在的 `@mlflow/core/dist/core/trace_manager` require 進來,並用字面 key
     `'mlflow.trace.session'` / `'mlflow.trace.user'`。
   - ⚠️ 不能改用 `updateCurrentTrace`:plugin 用 `startSpan` 建 span 但**沒設成 active
     context**,`updateCurrentTrace` 找不到「current trace」會靜默失效;一定要照原作者
     用 `parentSpan.traceId` 去查。
2. **patch 會被 plugin 更新蓋掉**:檔案在 `~/.cache/opencode/packages/.../dist/index.js`,
   plugin 重裝就回到壞版。→ 更新後重跑 `patch-mlflow-opencode.py`(idempotent)。
3. **plugin 預設完全靜音**:成功/失敗都不出聲(避免干擾 TUI)。→ 設
   `MLFLOW_OPENCODE_DEBUG=true` 才看得到 `[mlflow] ...` log。
4. **只在 `session.idle` 匯出**:對話沒跑完一輪就不會有 trace。若預設模型在 proxy 掛掉
   (本機:`minimax/MiniMax-M2.7`、`copilot/claude-haiku-4.5` 對不上 deployment),
   turn 直接失敗 → 永遠不 idle → 沒 trace,看起來像「tracing 沒裝好」其實是模型問題。
5. **只吃 `MLFLOW_EXPERIMENT_ID`(數字),不吃 NAME**:跟 Claude Code 的 setup CLI
   支援 `--experiment-name` 不同。跨機器/公網要先用 API 查出名稱對應的 id 再填。
6. **改 env / 套 patch 後要重開 opencode**:plugin 與 env 是**啟動時**載入,執行中的
    session 不會吃到新設定(同 Claude Code 要重啟)。

---

## 參考

- MLflow 官方文件:<https://mlflow.org/docs/latest/genai/tracing/integrations/listing/claude_code/>
- MLflow OTLP 接收(給 codex/pi 等 OTEL 工具用):<https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/>
- npm 套件 `@mlflow/claude-code`:<https://www.npmjs.com/package/@mlflow/claude-code>
- npm 套件 `@mlflow/opencode`:<https://www.npmjs.com/package/@mlflow/opencode>(0.2.0-rc.1,有 bug,需本 repo `patch-mlflow-opencode.py`)
- opencode 聚合 patch 腳本:`patch-mlflow-opencode.py`(本 repo 根目錄)
