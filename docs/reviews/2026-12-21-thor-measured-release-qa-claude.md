**結論：可以發布，但有兩處需要修正。** 我抽查的數字都和資料檔一致，兩支啟動腳本也確實會啟動報告描述的設定。

**需要修正**

1. **說明換 wheel 和換整條命令的差別。** `README.md:947-954` 和 `REPORT.md:71-79` 寫的 45.19→44.53 s、199.57→206.05 tok/s 和 3,968/3,968，來自主要的四組比較。依 `REPORT.md:4033-4034`，那組比較用的是 `11b0ccb` 的 wheel。實際發布的 `fea2200` 每個設定只重測一組（`REPORT.md:4460-4461`：200.12→206.21、45.18→44.50）。第 77 行的「unchanged wheel」只表示同一組內兩邊用同一個 wheel，建議直接寫出 wheel 版本。
2. **`README.md:975` 要寫出完整命令。** `--width 8` 只有 `thor-throughput 8 --width 8` 接受。前一段講的是 deterministic，讀者若把它加到 `thor-deterministic triton 8` 後面，`run_qwen4_5090.sh:54` 會直接報用法錯誤並退出。

**已核對、無誤**
- `profile-choice.json` 的 summary：速率、配對信賴區間、勝負判定、16/1,824 和 363/394/576。
- README 的 TTFT 差 77 ms 和請求時間差約 120 ms，都是用個別請求合併計算的 p95。
- `qTileTail`：重算個別請求的百分位數後一致。每輪的 p95 取最近排名，也就是第二高值。各次啟動的計數 3/1/3/6、139/192 輪，以及每個提示中位數變化 −5.57/−4.30 ms 都對得上。
- `qPeak`：每輪 p95 的中位數 447.55→445.62 ms，總長 95.62 分鐘。
- `tPeak`：分鐘數、最大的單輪 p95，以及 66/207 都一致。
- `after_stress` 的摘要、`validation.json` 的測試數、雜湊和 selector 計數也都一致。

**審查限制**
- 沒有重算 `qwen4.json`、`thor-tiles-http.json`、`width-command.json`，也沒看 SVG 圖。
- 沒有核對第 11 輪的 prefill 分組細節。
- 沒有執行測試或伺服器。
