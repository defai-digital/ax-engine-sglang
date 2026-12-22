**結論：暫緩發布，修正一項生命週期缺陷並完成 serving 驗證後，可作為實驗性 opt-in。** 路由隔離正確：Qwen4/Tendem 旗標互斥且版本分别鎖定；`defaults.py:_plan_thor_bf16_tiles` 檢查 checkpoint block=8、draft tokens=16，後續再要求 `FC1_TREE_N=32`。

1. **確認：載入失敗後無法乾淨重試或恢復原生路徑。**
   `ax_thor_bf16.py:install/load`（110–141）的失敗交易只還原 backend；外層 `ModelRunner.load_model` wrapper 與 `_installed` 仍保留。這影響同 process 的 recovery/retry。
   **重現：**擴充 `test_thor_bf16.py:test_worker_checks_backend_before_loading_and_rolls_back_on_failure`，在 weight error 後断言 `Runner.load_model is native`、`mm._installed` 已清除，再移除旗標啟動原生載入；目前會失敗。
   **最小修正：**load 失敗時同步還原這兩項，並加入失败後重試測試。

2. **假設：即時請求轉態可能暴露 standalone oracle 未覆蓋的呼叫。**
   `gpu_thor_bf16.py:check_shape/main` 已充分覆蓋 shape、數值、layout 與 graph replay，但不覆蓋 HTTP 的 prefill→decode、capture→replay、B4↔B8、greedy/tree→sampled/chain、長 prompt chunk tail、abort/retry。
   **測試：**用 installed wheel 做同請求序列的 flag on/off 配對測試，記錄實際 tile/fallback，並比較完整 token 輸出；發現差異再縮小至動態呼叫。此項目前是覆蓋缺口，不是已證明錯誤。

**發布證據：**完成 paired cold-start A/B 與 A/A，涵蓋 C1/C4/C8、上述轉態及 cold/warm cache；確認無錯誤啟動、無非預期輸出差異，並公布各負載完整請求延遲分布。收益可只限於可重現的負載區間，其他區間標為未知或可能回退。

**殘餘風險：**wheel 內容陳舊、Triton cache 跨啟用狀態污染，以及並發批次排程造成的表面輸出差異；相關研究完成前不能排除。此次僅靜態審查，未執行測試。
