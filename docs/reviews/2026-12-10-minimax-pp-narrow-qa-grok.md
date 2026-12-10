我先依指定順序讀量測報告、可選傳輸實作，以及先前刻意不改的結論，再依證據建議下一個小實驗。

量測與傳輸邊界已經對上。我接著核對先前刻意保留的驗證路徑，以及現有日誌能分開的瓶頸。

C1 打平、C4 掉約四成，是寬度 4 的目標驗證加上尾段三次全詞彙草稿太貴，不是驗證被改壞。32K、一步這輪跑完後，先不要改寬度、微批次或傳輸；只有 C4 仍落後、而且接受長度仍明顯大於 1 時，才做一輪配對的 C2，並用現成的 profiler 區間看瓶頸落在哪。

## 這次損失在說什麼

證據是兩台 Thor、同一條 10GbE QSFP、PP2/TP1、同一份 NVIDIA M2.7 NVFP4 與 BF16 KV。調過的 stock（CUTLASS、decode graph、`SGLANG_PP_COMM_OVERLAP` 與 `SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD`）是 **17.46 / 42.72** tok/s。全詞彙、三步、目標寬度 4 的 EAGLE3 是 **17.42 / 25.66**。C1 落在第二次 stock 開機的 17.32 旁邊。C4 比第一次 stock 低 39.9%，比第二次的 39.98 低 35.8%，大於第二次開機裡 42.57 與 37.68 的波動。TTFT 只從 420 / 675 ms 升到 447 / 793 ms，所以掉的是 decode。兩邊 C1、C4 都是 8/8 答對且完整。尾段有 target-verify 與 draft graph replay。原生驗證器每次大約推進 **2.0–2.6** 個 token。

因此這條接力是通的，原生 `run_eagle_verify` 也還在。先前審查留下的邊界仍然成立：rank 0 沒有 draft worker，只跑驗證形狀的目標段；尾段起草與接受長度、bonus、下一輪鏈都走 stock。插件只把早期層特徵放進既有的 `dspark_hidden_states` 槽。

和吞吐對得上的讀法是：每次驗證每個請求要跑 4 個目標 token，卻只交出約 2.0–2.6 個輸出 token。C4 時 stock 從 C1 的 17.46 升到 42.72（2.45 倍），候選只從 17.42 升到 25.66（1.47 倍）。多出來的目標列，加上只在最後一級跑的三次全詞彙草稿，在單請求時剛好把接受增益吃掉，在四請求時就虧了。這是和數字一致的成本解釋，不是已拆開的計時。

## 32K、一步之後只加一個對照

這輪已經在拆成本。`draft()` 在最後一步之前就停，一步時沒有後續的 `draft_runner.forward`；draft-decode graph 也只在 `speculative_num_steps > 1` 時捕捉。日誌裡沒有 “Capture draft decode CUDA graph” 是預期結果。Draft-extend 仍會跑一次草稿前向，詞彙從 200,064 降到 32,000，驗證寬度變成 2，也就是仍會檢查那一個提案再加 bonus 的最小寬度。

依那輪的 C1、C4 與接受長度分三種情況。

兩邊都超過較高的 stock 數字（17.46 與 42.72），接受長度仍大於 1，而且 8/8 仍在：用同一次開機設定再跑一輪。Stock 的 C4 已經在兩次開機間從 42.72 掉到 39.98。差距小於這段波動，就不能算贏。此後不要加寬、不要改微批次、也不要改傳輸。

C1 已過線而 C4 沒有，或兩邊都還沒過線但接受長度仍明顯大於 1：做一輪配對 **C2**。同一對機器、同一檢查點、同一組 overlap 旗標，stock 對上剛剛那次一步 32K，工作負載仍是固定 token、64 輸出。四個 request slot 時，預設 `pp_max_micro_batch_size = max(max_running_requests // 2, 1)` 是 2，所以 C4 會佔滿 PP2 的兩個微批次，C2 則是每個微批次一個請求，這是環形管線剛好填滿、而每個請求仍只驗證 2 個 token 的最小負載。Stock 那 8.2% 的 C4 overlap 增益遠小於現在的四成落差，但草稿變便宜之後，剩下的差距可能就是這個量級。C2 用來分開「寬度 2 的驗證在滿管線時就已經虧」和「只有 C4 那種批次才虧」。

接受長度掉到大約 1：停。全詞彙那輪已經能穩定交出 2.0–2.6，所以這會是 32K 草稿或 draft id 映射的問題，不是微批次或線路問題。不要靠放寬驗證或近似目標把速度做出來。

寬度 2 不必另開一輪，一步配置的 `num_draft_tokens` 就是 2。這次虧掉的是寬度 4。`topk=2` 會再增加驗證列，插件也拒絕 `topk != 1`。

## 怎麼判定，以及什麼才算成功

C2 與一小段穩態 decode 一起抓。`/start_profile` 配合 `SGLANG_TORCH_PROFILER_DIR`，或打開已有的 `SGLANG_ENABLE_NVTX_SCHEDULER`、`SGLANG_RECORD_STEP_TIME`。PP 迴圈裡已經有 `run_batch`、`send_proxy_dict_to_next_stage`、`recv_res_dict_from_prev_stage`、`send_res_dict_to_next_stage`、`process_batch_result`。尾段還有 `spec_stage_span("draft")` 與 `spec_stage_span("draft_extend")`。接受長度沿用上次報出 2.0–2.6 的那份驗證統計；scheduler 也已累計 `spec_total_num_accept_tokens` 與 `spec_total_num_forward_ct`。

讀區間的方式：

- `draft` 應只剩取樣。若裡面仍有草稿模型 kernel，跑到的就不是一步路徑。
- 兩邊的額外時間大多在 `draft_extend`：瓶頸是那一次 32K 草稿前向。微批次與傳輸改不動它。
- 兩邊的 `run_batch` 隨每個請求 2 個目標 token 變長，其餘區間很短：瓶頸是較寬的目標驗證。寬度已經是 2。
- C2 接近 stock、C4 仍明顯落後，而且 rank 0 在兩次 `run_batch` 之間的空檔對上 rank 1 的 `draft_extend`：剩下的是管線氣泡。下一個旋鈕仍是現成的 `pp_async_batch_depth=1`，C1 必須維持原速。投機接力時，驗證輪必須先交換輸出，否則環會死鎖；`SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD` 在 `_pp_spec_relay` 為真時不會套上。Trace 裡若看到這次 recv 停在關鍵路徑上，那是既有旗標的差異。
- 預設捕捉層是 2、31、59。偶數切開 62 層時，跨過尾段的只有一條寬度 3072 的前綴，C2 驗證大約是數十 KB。只有當 proxy 等待佔了步驟的一大段、而且不是這點傳輸量能解釋的時候，才有理由改 decode 傳輸。三步全詞彙在 C1 已經打平，單純頻寬解釋站不住。

成功是：C2 與 stock 的差距遠小於 C4 的差距，接受長度仍大於 1，8/8 仍在，而且 trace 把上述四種時間對上其中一種。若兩輪開機的 C1 與 C4 都高於 17.46 與 42.72，同樣接受長度與 8/8，這條配置就可以收。失敗是：C2 已經吃掉大部分 C4 落差且時間在 `run_batch`，或接受長度回到大約 1，或答案不再 8/8。這三種都不支援加寬、重打包或另寫一套 PP 傳輸。
