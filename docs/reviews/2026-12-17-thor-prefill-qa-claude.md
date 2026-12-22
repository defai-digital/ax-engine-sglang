## 結論

`--max-prefill-tokens 4096` 可以加進 deterministic launcher。顯式 prefill graph 目前證據不足，先別放進去。

## 阻礙項（依嚴重度）

1. **已確認：doctor 看不到新參數。** `doctor.py` 的 `SERVER_FLAGS` 沒有 `--max-prefill-tokens`，`parse()` 會把它歸進 `unchecked`，報告只會列成「not checked」。`test_tendem.py` 也就無法透過 `doctor.parse` 斷言這個值。
2. **已確認：四槽沒有任何量測。** `tcapOff`、`tcap4096`、`tcap4096g` 三組全是 slots=8、`max_total_tokens` 32768。四槽的 KV pool 是 16384，graph 記憶體和准入情形都沒有測過，但 `test_deterministic_server_and_doctor_use_the_same_static_tree` 對 4 和 8 用的是同一套參數。
3. **已確認：graph 的收益還沒成立。**
   - 短 prompt 的 C8 fixed 三組是 224.05、223.48、223.85，幾乎一樣。
   - 短 prompt 每組 609 到 777 token，遠低於 4096，所以 budget 本來不會改變它們的批次。但 `tcap4096` 的 C8 stream 還是比 `tcapOff` 低 3.8%。可見單次 stream 的雜訊至少有 4%，239.71 那個數字不能拿來當證據。
   - 長 prompt 的速率不受 graph 影響（60.25 對 59.89）。
   - 真正的收益只有 C1 短 prompt：stream 和 fixed 都快約 3%，TTFT 從約 257 ms 降到約 185 ms。
   - 代價是啟動多 24.56 s、記憶體約 2 GB（`before_mib` 從 87360 降到 85704）。
4. **已確認：budget 也省記憶體。** group 邊界的最低可用記憶體，`tcapOff` 從 87304 掉到 76990 MiB（約 10 GiB），`tcap4096` 只從 87360 掉到 82826 MiB（約 4.4 GiB）。這些都是邊界取樣，會漏掉 forward 期間的瞬間峰值。
5. **推測：graph 上限低於 budget 時，同一台 server 會混用 graph 和 eager。** `tcap4096g` 從沒跑過 eager prefill。它和 `tcapOff` 的 digest 相同，只能說明這幾種批次下 graph 和 eager 結果一致。上限設 512 時，C1 短 prompt 走 graph，但 609 到 777 token 的 C8 短 group 會走 eager，這種情況還沒測過。上限 1024 則能涵蓋短 group。
6. **推測：准入邊界。** 關掉 chunk 以後，大概只能靠「批次第一個請求可以超出 budget」這條例外，才能收進比 budget 長的 prompt。目前 4096 不小於 context 長度，所以沒事。但不能把 graph 上限（512 或 1024）誤當成 budget 來設，應在測試裡斷言 budget 不小於 `--context-length`。
7. **重啟一致性。** graph 請用 `--cuda-graph-bs-prefill` 給明確清單，不要用 max 讓它自動推導。每次啟動都要從 log 記下實際的 `prefill_buckets`，確認 `READY_TIMEOUT` 涵蓋 capture 時間，並比對各次啟動的 C1 digest。

## 建議配置

- **現在就做：** 只在 `run_tendem_thor.sh` 的 deterministic `options` 加上 `--max-prefill-tokens 4096`。throughput profile 和 `defaults.py` 都不動，test 第 58 行對 throughput 的斷言保留。
- **graph 有條件再加：** 只有 1024 那次重測在 C1 上確實勝出，才加 `--cuda-graph-bs-prefill 32 64 128 256 512 768 1024`。

## 升級測試

1. **單元測試：** doctor 能解析 `--max-prefill-tokens`；deterministic 兩種槽數都帶 4096，且不小於 context 長度；throughput 不帶 budget 也不帶 graph；doctor 沒有 unchecked 參數。
2. **硬體測試：** 4 槽和 8 槽各做兩次冷啟動，順序為控制組、候選、候選、控制組。
   - 負載：現有的 32 長加 24 短，再加 8 個各自小於 1024、但合計 1100 到 1500 token 的 prompt。
   - 每種模式各跑 3 次。
3. **通過門檻：**
   - 所有回覆都和 `tcapOff` 的 C1 digest 一致：短的 `e003d9…`，長的四組 digest。
   - C1 的收益要大於同一組內各次之間的差距。
   - 長 prompt 的 fixed8 不比控制組低超過 2%。
   - 最低可用記憶體不低於控制組減去 graph 大小。
   - 每次啟動都跑 `stress_multiuser.py --abort-after-first-chunk` 和 `mixed_requests_check.py`，兩者都要通過。

## 斷線檢查

現有的 gate 走 `/generate` 並顯式呼叫 `/abort_request`。斷線檢查能補上另一條路：`/v1/chat/completions` 在 client 關掉連線時，由 server 自己發現並釋放 slot。它能證明的是功能面：slot 可以被重新使用、其他還在跑的串流不受影響、server 仍然存活。它證明不了 abort 真的發生過。

**最小測試（4 槽、deterministic）：**
1. 開 1 個 bystander 串流（512 token，`ignore_eos`），再開 3 個 victim 串流。
2. victim 收到第一個內容 chunk 後，直接關閉 socket，不呼叫 abort。
3. 立刻再送 3 個新的 greedy 請求。

**通過門檻：**
- 新請求的 TTFT 要小於 victim 剩餘的生成時間（約 500 token，大概 30 秒以上）。如果 slot 沒被釋放，新請求就得排在 victim 後面。
- 新請求和 bystander 的輸出都等於各自的 C1 參考。
- 最後 `/health` 回 200。

**用語上：** 只能寫「slot 在 X 秒內可再准入」，不寫「已 abort」或「pool 已完全回收」。log 裡的 abort 行和 `#running-req` 只記錄、不當 gate。
