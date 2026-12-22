# Thor JSON 約束完成率與延遲設計審查

只讀本工作樹，不執行測試，不編輯檔案，不連網，不進入遠端主機，不委派。請用繁體中文回覆。
本次請聚焦決定是否值得為此次觀察增加啟動選項，並設計可以否決變更的小型對照。

## 實機現象

Thor-01 的 Qwen4、確定性、寬度八、八槽、`AX_DFLASH_MIXED_GREEDY=1` 有一例
採樣 JSON object 在 64 token 截斷。191 個 bytes 中 190 個是空白，
移除空白後是一個有效物件的前綴。伴隨請求使用 `check_qwen4_mixed.companion`
產生的重複 token。相同順序新啟動有重現。使用實際聊天模板與清楚指令的同 schema
JSON 都能解析。共 336/336 筆同批 greedy 與 C1 相同。這是輸出達上限，
沒有證據指向 grammar 產生不合法的自然停止。

兩台已安裝 SGLang 都用 xgrammar，設定中的 constrained_json_disable_any_whitespace
預設 False。上游另有 constrained_json_max_whitespace_cnt。打算只在診斷啟動中
更動一項，維持預設行為。可用一般 AX CLI 設定。

## 閱讀順序

1. `benchmarks/sglang/run_qwen4_5090.sh` 和 `run_tendem_thor.sh` 的 Thor 確定性與 mixed 分支。
2. `benchmarks/sglang/check_qwen4_mixed.py`、`check_tendem_mixed.py` 和 `mixed_requests_check.py`。
3. `results/thor_nvfp4_hotpath/REPORT.md` 的 Mixed verification on the installed server、
   Tendem with a fixed chain、Seeded sampling and server history 三節。

## 回答格式

1. 這種失敗的影響範圍，哪些改動會造成不必要的行為或品質改變。
2. 如要測試 compact JSON，如何比較合規完整率、同伴穩定、吞吐與延遲。
   請說明最小有意義的負載、控制、門檻。
3. 建議留在一般 CLI 說明、增加明示選項、或不做變更。請提出一項理由和一項放棄條件。
4. 最多 650 中文字，省略執行歷程及絕對路徑。
