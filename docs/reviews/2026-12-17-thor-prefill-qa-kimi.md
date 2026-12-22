### 阻礙晉升（依嚴重度）

1. **高｜已確認：缺少四槽及同設定冷重啟證據。** `run_tendem_thor.sh:29-38` 的 deterministic 分支同時涵蓋 4、8 槽，但三個 `tcap*` 都只有八槽、各一次啟動；`test_tendem.py:93-115` 的 `test_deterministic_server_and_doctor_use_the_same_static_tree` 僅檢查旗標與 plan。現有 160/160、120/120 及相同 C1 digest 證明這三次啟動一致，尚不能證明四槽或重啟一致性。

2. **高｜成本已確認，OOM／准入風險屬假設。** 22 張圖增加 24.56 秒、2 GB；啟動器使用 `--mem-fraction-static 0.85`（`run_tendem_thor.sh:50-52`）。`tendem-long.json` 的 `available_mib` 是主機記憶體抽樣，會漏掉 forward 瞬時配置，不能取代 GPU 峰值。最長僅測 3,904＋64 tokens，未覆蓋合法邊界及超長請求；可能影響四槽 KV 餘量、請求准入或造成排程停滯。

3. **中｜已確認：`doctor` 不認識新預算旗標。** `doctor.py:58-116` 的 `SERVER_FLAGS` 缺少 `--max-prefill-tokens`；`parse()` 只會把它列入 `unchecked_flags`，仍可能回報成功。`--cuda-graph-bs-prefill` 已受支援。應補 scalar 旗標及 4／8 槽、`serve`／`doctor` 參數斷言，並斷言 throughput 不含兩項新設定。

4. **中｜已確認：單獨設預算會回退短提示。** `tcap4096` 的短提示 C8 從 226.59 降至 217.94 tok/s（−3.8%），不宜單獨晉升；加圖後為 239.71，長提示則與無圖預算版相近。

### 建議設定與驗證

僅在 deterministic 分支採用 **`--max-prefill-tokens 4096` 加完整的 22 個圖尺寸**：
`32 64 128 192 256 320 384 448 512 640 768 896 1024 1280 1536 1792 2048 2560 3072 3584 3840 4096`。八槽先晉升；四槽通過同規格測試後再套用。throughput 與一般 AX 預設保持原狀；若 512／1,024 版本達到相同門檻，優先選較小圖集。

晉升測試採 `tcapOff=A`、`tcap4096g=B`，以 **A→B→B→A 冷啟動**，4、8 槽分別執行並反轉並發及提示順序。每次 B 必須：

- 長、短提示全部符合共同 C1 token IDs，且與另一次 B 完全相同。
- 短提示 C8 高於配對 A，長提示維持約 60 tok/s、p95 TTFT 不高於 A。
- 驗證 4,032＋64、4,095＋1 tokens、C8 長短混合及超 context 的乾淨拒絕，無掛起。
- 記錄實際圖清單、GPU 擷取／運行峰值與請求錯誤；完成現有 abort、mixed 檢查。

### 客戶端斷線

`stress_multiuser.py:72-105` 的 `cancel_live_stream` 只覆蓋明示 `/abort_request`；`mixed_requests_check.py` 全部是非串流請求。斷線測試可額外覆蓋 **TCP close 的服務端傳播及後續請求是否受污染**。

最小測試：開啟 512-token、忽略 EOS 的串流 chat，收到首個非空 SSE 後、下一 chunk 前直接關閉 socket，全程不呼叫 abort。只記錄本地確認的關閉；隨後要求健康檢查、新請求准入及 C1 參考 digest 全部通過。`last_usage()` 的抽樣池數值可附作遥測，但不宣稱看見 `abort` finish reason 或完整池回收。
