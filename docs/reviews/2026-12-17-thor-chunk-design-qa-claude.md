## 建議

先不要把這個補丁放進發行版。原生設定 `tcap1s`（512 token 分塊、`--prefill-max-requests 1`）已經做到長提示的提升，而且輸出全部一致。建議先把 `run_tendem_thor.sh deterministic` 目前的 `--chunked-prefill-size -1`（第 32 行）換成 `tcap1s`。補丁只留作診斷，要等它在下面列出的 HTTP 比較裡贏過 `tcap1s` 才考慮。

## 證據（已量測）

- **`tcap1s`**
  - 長提示 160/160 一致，四組的 C1 摘要都和不分塊相同。
  - 長提示 C8 fixed／stream 為 69.86／69.90 tok/s，stream p95 TTFT 9.53 s。
  - 預填 graph 只建到 512，佔 1.11 GB。
- **`tcap4096g`**：長提示 59.90／59.89 tok/s，p95 14.52 s，預填 graph 佔 2.0 GB。
- **`tcap1g`**（4,096 分塊、每次一個請求）：長提示 64.2 tok/s，p95 11.36 s。可見在每次一個請求時，小分塊反而較好。
- **短提示代價**（`tcap1s` 對 `tcap4096g`）：
  - C8 fixed 200.67 對 223.85，−10.4%。
  - C8 stream 226.18 對 239.71，−5.6%。
  - C4 fixed 130.90 對 139.72，−6.3%。
- **`tcap2g`** 在 `checks.json` 是 `done:false`，這個原生試驗沒有跑完。

## 假設（尚未量測）

1. 補丁能收回短提示損失的哪一部分。
2. 某個請求的後續分塊和新的完整請求放在同一次預填時，結果是否仍逐位元相同。現有資料完全沒有測到這種組合：`tcap1s` 每次只排一個請求，不分塊時不會有後續分塊，512 分塊的舊結果又無法把跨界請求和同批請求分開看。GDN 狀態接續和 `cu_seqlens` 混在一起，正是最可能出問題的地方。

## 風險（依嚴重度）

1. **正確性**
   - 上面第 2 點的混批情況沒有測過。
   - `full_untruncated_fill_ids - prefix_len` 不一定等於原函式拿來判斷截斷的量。retract 後重新進入的請求，或 page_size 取整，都可能讓判斷失準。應改用原函式用的同一個欄位（`extend_input_len`）。
2. **啟用條件**：只在下列條件全部成立時啟用，其他情況一律拒絕啟動，並要求明確的 opt-in 環境變數：
   - SM110、`_single_thor`、有要求 deterministic、走 tree 路線。
   - `chunked_prefill_size>0`、radix 關閉、mixed chunk 關閉、`prefill_max_requests` 未設定（設成 1 時補丁沒有作用）。
   - schedule policy 為 fcfs，沒有 priority、dynamic chunking、PD disaggregation、HiCache、DP attention、LoRA 或多模態。
3. **逐程序啟用與版本**
   - 補丁必須安裝在 scheduler 程序裡，並放在 `installation()` 範圍內，啟動失敗時才能 rollback。
   - SGLang 版本要精確等於 1.0.0；`AX_ALLOW_UNTESTED_SGLANG` 不能放行它。
   - 用 `rebuild_function` 那種字串計數方式核對原始碼中 `prefill_max_requests` 那段檢查。
   - 補丁要包在 `capacity_decision` 外層，免得先做了容量估算才被拒絕。
4. **飢餓**：OTHER 會中止這一輪的收件，所以 fcfs 下佇列前端不會被後面的請求越過，長請求最多晚一輪開始。如果是 lof、priority 等會重排佇列的策略，長請求可能一再被拒，因此只能在 fcfs 下啟用。
5. **殘留狀態**：補丁在任何配置發生前就返回，但 `init_next_round_input` 已經執行過。需要確認的是 KV 和 mamba slot 的空閒數回到初始值、`chunked_req` 是 None，以及請求還在等待佇列時被取消能乾淨移除。現有資料只有 `available_mib`，沒有記錄 pool 計數。

## 支持補丁需要哪些 HTTP 比較

- 同一台 Thor-02、同一個 wheel，以 A-B-B-A 順序重啟，比較補丁、`tcap1s` 和 `tcap4096g`。
- 120 個短提示加 32 個長提示，正反兩種順序，C1／C4／C8 都跑 fixed 和 stream。

通過門檻：

- 所有摘要都和不分塊的參考相同。
- C8 fixed 至少 212 tok/s（收回一半差距）。C4 也要回升。
- 長提示吞吐不低於 69.9 tok/s 減掉約 1% 的伺服器波動，p95 不高於 9.53 s。
- 以平均請求時間判斷，不看尾端 tok/s。

另外要做兩個針對性測試：

- 用 Poisson 到達混合長短提示，記錄每次預填的組成，確認後續分塊和新請求同批的情況有出現，而且一致。
- 測接近上限時的 retract 和取消，結束後核對 pool 計數。

## 更簡單的做法

採用 `tcap1s`，接受短提示 C8 fixed 約 10% 的代價。要補試的話，可以跑 1,024 分塊加 `--prefill-max-requests 1`。不要指望 `--prefill-max-requests 2`：它在設計上就擋不住第二個請求跨越分塊邊界，而且 `tcap2g` 也還沒跑完。
