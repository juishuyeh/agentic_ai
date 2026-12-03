# agent_in_app：用圖控制 app 內的 LLM 流程

## 要解決的問題

有些 app 的設定對一般使用者不友善：要設哪些值、照什麼順序設、哪些值合法，都得先懂才能操作。
加一個 LLM 助手可以讓使用者用自然語言回答，但如果讓 LLM 自己決定下一步做什麼、什麼時候算完成，
結果就難以預測，也難以測試。

這裡的做法是**由程式決定流程，LLM 只負責把人話對應成合法的值**：

- 流程畫成一張圖：節點是步驟，邊決定下一步。
- 遇到需要人回答的節點就停下來，把問題回傳給前端。
- 使用者的回答由 LLM 轉成值，例如把「excel 那種」轉成 `xlsx`。這個值一律再經過程式驗證，不合法就重問同一題。
- 下一步去哪由一般函式（router）決定。router 只能回傳事先列好的標籤，回了別的就報錯，不會用猜的。
- 整個流程的狀態（目前停在哪個節點、重試了幾次、走過哪些節點）是可以轉成 JSON 的 dict，
  所以隨時可以存檔，之後再從同一個地方繼續。

## 互動範例：報表設定精靈（`wizard/`）

用 PySide6 做的 GUI，照上面的做法分層。報表有四個設定：格式、合計列（只有 markdown 才有）、小數位數、標題。確認後把內建的示範資料寫成 csv、markdown 或 json。

操作方式是**一句話變草案**：

1. 第一步用一句話描述要的報表，例如「給主管看的 Q3 季報，金額取兩位，最後加總」。也可以留空。
2. LLM 把這句話抽成草案（JSON）。每個欄位各自經過 ops 驗證：合法的寫進設定，不合法的略過並在訊息區說明。
3. 流程圖只問草案缺的欄位。描述夠完整的話，會直接跳到確認頁。
4. 確認頁有三個按鈕：寫出、修改（挑一項重答）、取消（清空重來）。確認頁只收按鈕，不經 LLM 解讀。

LLM 只做兩件事：把描述抽成草案、把「用說的」回答對到選項。問哪些題、下一步去哪、能不能寫檔，都由程式決定。

```bash
cd agent_in_app
uv run --no-project --with pyside6-essentials python -m wizard
```

- 選擇題都能直接點選項，也能在「或用說的」打自然語言，例如「兩位就好」。
- 「用說的」交給 LLM 對應成選項。LLM 設定放在 `wizard_config.json`（本機檔，不進版控），格式照 `wizard_config.example.json`：

  ```json
  {"llm": {"enabled": true, "base_url": "http://localhost:4000/v1", "model": "<模型名稱>",
           "api_key_env": "LLM_API_KEY", "timeout": 20, "extra_body": {}}}
  ```

  金鑰不寫進設定檔，`api_key_env` 只寫金鑰放在哪個環境變數。環境變數 `LLM_BASE_URL`、`LLM_MODEL` 有設的話會蓋過設定檔。
  兩者都沒有時改用 `KeywordDemoLLM`：關鍵字對應，不是真的 LLM。右上角會顯示目前用的是哪一個。
- 每次問 LLM，訊息區都會印出它回了什麼、花多久；失敗時印出原因，並改成只收選項。
- 取消勾選「用 LLM 理解我說的話」，就只收選項本身，流程照樣走得完。
- 「儲存 job」會把設定和流程停在哪一步存成 JSON，下次「開啟 job」從同一步繼續。
- 輸出預設寫到執行目錄下的 `wizard_out/`，可以用「輸出資料夾…」改。

| 位置 | 內容 | 不能做什麼 |
|---|---|---|
| `wizard/core/` | `report.py` 排版規則、`ops.py` 每個動作一個函式並驗證、`job.py` 存檔 | 不 import 介面、LLM、網路套件 |
| `wizard/flow/` | `engine.py` 引擎、`report_flow.py` 流程圖、`prompts/` prompt 檔 | 同上；節點只呼叫 ops |
| `wizard/llm.py` | LLM 轉接層：讀設定、OpenAI 相容端點或關鍵字示範、記錄每次呼叫 | 只由 GUI 建立後注入 flow |
| `wizard/gui/app.py` | 視窗；只呼叫 `step` 和 ops | 不直接改 job |
| `tests/` | ops、流程（含每一步存檔再載回）、邊界、GUI（pytest-qt 真的按按鈕） | 測試不會開檔案對話框 |

```bash
uv run --no-project --with pyside6-essentials --with pytest --with pytest-qt python -m pytest -q
```

## 檔案

| 檔案 | 內容 |
|---|---|
| `flow_min.py` | 最小引擎，約 90 行，沒有相依套件。包含 `Ask`、`Node`、`Graph`、`step` |
| `test_flow_min.py` | 示範流程與 6 個測試：假 LLM 跑完整流程（含寫檔前確認）、中途存檔再載回、不用 LLM 只靠選項走完、重試上限、router 回未定義標籤、存檔節點不存在、`compile()` 擋下壞圖 |
| `miniflow.py` | 較早的完整示範，執行後會印出逐步的對話過程 |
| `research-2026-12-03.md` | 查證報告：把 LLM agent 加進 app 的常見主張，逐條附官方來源和原文摘錄 |

## 引擎的四個零件

- **`Ask(prompt, kind, options)`**：要問使用者的問題。`kind` 是 `choice`、`text` 或 `confirm`。
  前端依 `kind` 決定怎麼呈現：GUI 畫成選項按鈕，聊天介面寫成一句話，API 直接回傳 JSON。
- **`Node`**：分成兩種。
  - 問人的節點有 `ask`、`parse`、`apply` 三個函式：`ask` 產生問題，`parse` 把回答轉成值（可以使用 LLM），`apply` 把值寫進狀態。
  - 自動執行的節點只有 `act`。
- **`Graph.add(node, then)`**：`then` 可以是固定的下一個節點名稱，也可以是 `(router, {標籤: 下一個節點})`。
  `compile()` 會在建圖時檢查兩件事：有沒有指向不存在的節點、有沒有走不到的節點。
- **`step(graph, job, run, answer, llm)`**：從目前節點一路往下走，遇到需要人回答的節點或走到終點就回傳。
  這個函式沒有常駐的迴圈，每次呼叫都能從存檔繼續，所以 CLI、API、GUI 都可以用同一個函式。

## 設計上的規則與理由

1. **LLM 不 import 進引擎**：`llm` 以函式參數傳入。這樣測試可以換成結果固定的假 LLM，換模型或換端點也不用改引擎。
2. **LLM 的輸出只是提案**：`parse` 的結果一定經過 `apply` 驗證。LLM 可能誤解使用者的意思，但不合法的值進不了狀態。
3. **重試有上限**：同一題連續失敗 `MAX_RETRY` 次後就不再用 LLM，只收選項本身。LLM 掛掉或一直誤解時，流程照樣走得完。
4. **步數有上限**：超過 `MAX_STEPS` 步就報錯，避免圖裡有迴圈時無限執行。
5. **存 LLM 的結果，不存對話**：LLM 每次的輸出可能不同，載入存檔時不能重算，所以要存的是解析後的值。
6. **有副作用的節點前面一定是 `confirm`**：寫檔、送出這類動作，前面必須放一個 `kind="confirm"` 的節點讓人按下確認。一般的是／否設定則用 `choice`。
7. **存檔對不到節點就報錯**：圖改版後，舊存檔停的節點可能已經不存在。這時回傳 `INVALID_JOB`，不會直接丟出 KeyError。

## 執行

```bash
cd agent_in_app
uv run --no-project --with pytest python -m pytest -q test_flow_min.py   # 6 passed
python miniflow.py                                     # 逐步印出示範對話
```

## 什麼時候不夠用

這個引擎適合「步驟事先畫得出來」的流程，例如設定精靈。以下需求它都不支援：

- 平行執行多個分支
- 子圖
- 把 LLM 輸出逐 token 串流到前端
- 多人共用的存檔後端

需要這些功能時，可以改用 LangGraph。節點都是純函式，搬過去主要是改寫成它的 `add_node` 和 `add_conditional_edges`。
