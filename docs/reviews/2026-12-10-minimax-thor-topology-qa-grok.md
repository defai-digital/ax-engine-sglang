我先只讀這三份指定材料，把已測量、估算和假設分開，不會改檔、連主機或啟動模型。

報告裡的端到端數字和兩支探針的計時方式還對不上那組 26.68 / 15.13 ms，我在本地結果裡核對這組 GEMM 數據的出處。

預檢的單次 all-reduce 時間會偏樂觀。在把它看成 TP2 可行之前，先按「中間夾著計算的單次 collective」來解讀；TP2 只有在這個保守時間下仍然便宜時才值得跑，而且必須先跑未改動的 stock TP2。

## 量測缺陷

缺陷在 `probe_thor_allreduce.py`，不在已經暖機過的 MoE 探針。預設 `--graph-ops 16` 時，同一張 CUDA graph 對同一塊緩衝區連續做 16 次 all-reduce，再把 GPU event 時間除以 16。這 16 次之間沒有 attention 或 MoE，60 個樣本之間也沒有 barrier。8 B 與 6 KiB 在 10GbE socket 上是延遲主導的訊息，背對背 collective 可以在 NCCL proxy 裡重疊，所以 `median_gpu_us_per_call` 低於「兩段 GEMM 之間那一次 all-reduce」露在關鍵路徑上的時間。用這個商數宣布 TP2 可行，會把拓撲說得太便宜。

MoE 探針裡，第一個看似的 tactic 勝出是暖機前的排程假象，現行程式的 700 ms 暖機已經把它消掉。`first.json` 沒有 `warm_ms`，2-row paired 的 stock 兩次樣本是 540.0 µs 和 410.5 µs，兩點中位數被拉到 475.3 µs；晚測到的 `g1_38` 穩定在 411 µs。暖機後的 `layer1.json` / `layer32.json`（4 rounds、bank 16、replay 16）裡，1–2 row 最快的 explicit tactic 只比 stock 低 0.1–1.1%。`g1_15` 在兩層、所有形狀上都慢 17–33%，而且輸出與 stock 逐位元相同。

## 實測

雙 Thor、釘死的 M2.7 NVFP4、PP2/TP1、BF16 KV、10GbE socket：

| 配置 | C1 tok/s | C4 tok/s |
|---|---:|---:|
| Stock SGLang 1.0.0，decode graph、CUTLASS、native PP overlap，第一次開機 | 17.46 | 42.72 |
| 同 stock，第二次開機 | 17.32 | 39.98 |
| 目前最佳 AX：1-step 32K EAGLE3、多一個 native PP slot、34/28 層 | 18.53 | 33.45 |
| 1-step EAGLE3，無額外 slot，兩次開機 | 18.92、18.82 | 27.92、27.97 |
| C2：stock / 1-step EAGLE3 | 27.14 / 24.14 | — |

Stock 的 C1 / C4 中位 TTFT 是 420 / 675 ms。1-step 無額外 slot 的 C1 TTFT 是 445 ms 與 443 ms。第二次 stock 開機的兩段 C4 分別是 42.57 與 37.68 tok/s。C4 領先 stock 的幅度約 21.7%（42.72 對 33.45）。C2 上 EAGLE3 慢 11.1%。

額外 PP slot 把 rank 0 等 pipeline 輸出的中位時間從 99.5 ms 降到 11.2 ms，C4 升到 32.77 tok/s。同一條 trace 裡，verify step 從 24 個 batch-2 變成 8 個 batch-2 加 16 個 batch-1。Relay-only、把 request limit 升到 8、兩步 draft、2,048-token prefill chunk、補上 size-3 graph，C4 都落在 27.69–32.65，沒有超過 33.45。

給定的 C4 GPU-event 加總：scheduler batch 2 時，rank 0 grouped MoE GEMM 在較大的 verify 輸入上是 26.68 ms，native decode 同形狀是 15.13 ms。報告裡 stock 的 24 個 decode step 上，grouped CUTLASS 佔 rank 0 的 kernel 時間加總 375 / 726 ms、rank 1 為 383 / 862 ms。無額外 slot 的 C4 trace 中位 GPU step 是 stock 30.7 / 37.7 ms（rank 0 / 1），1-step EAGLE3 是 43.9 / 47.0 ms；draft extend 是 3.3 ms。這些都是 event 加總或 span，不是獨佔時間，也不是 QSFP 往返時間。

暖機後的單層探針載入完整 256×3072×1536、top-8 NVFP4 bank，並在 replay 時改 activation 與 routing；全部 variant 與 stock 逐位元相同，graph 也能看到改過的輸入。Layer 1 的 stock 中位數：1 row 約 292 µs，2-row paired 422 µs、independent 530 µs，4-row paired 758 µs、independent 968 µs。Layer 32 同形狀是 293、414、539、775、994 µs。8-row 最大的中位優勢約 3.4%（layer 32，independent，`g2_84` 1698 µs 對 stock 1758 µs）。

品質：上述 EAGLE3 配置與第二次 stock 開機的客觀題都是 C1 8/8、C4 8/8，且答完。Greedy 2,048-token 開放題兩邊都完成同一題 2/6。抽樣盲測（seed 42、temperature 1.0、top-p 0.95、top-k 40）stock 完成 3/6、1-step EAGLE3 完成 4/6；三位審查者認為可比較的完成答案沒有重大事實錯誤。這是單一 seed 的小樣本。

1-step 的接受長度只記了混合區間 1.5–1.8 個已驗證 token；三步、寬度 4 的區間是 2.0–2.6。報告沒有分開的 C1 與 C4 accepted/proposed。

## 估算

62 層來自已跑過的 31/31 與 34/28 切分。探針註解裡每一層是 1 次 Q/K all-reduce（每 token 2 個 FP32，8 B）和 2 次 hidden all-reduce（attention 輸出與 MoE 輸出，各 3072 個 BF16，6144 B）。每步 186 次 collective，次數不隨 batch 變，訊息大小會變。

把 186 次都算進關鍵路徑時，每步通訊時間是 186×L。Stock 在 scheduler batch 2 的尾段 span 是 37.7 ms，所以 L = 100 µs 對應 18.6 ms，L = 200 µs 對應 37.2 ms。10GbE 線速下 6144 B 的傳輸時間約 4.9 µs；這是線速地板，不是這條 QSFP 的 NCCL 延遲。

26.68 / 15.13 = 1.76 倍。Layer 1 上 4-row paired / 2-row paired = 758 / 422 = 1.80 倍。若 scheduler batch 2 的 native decode 是 2 個 token，而 1-step verify 寬度 2 使 verify 輸入變成 4 個 token，單層探針的放大倍數和 trace 的放大倍數落在同一段。除以混合接受長度 1.5–1.8 之後，每個輸出 token 的 MoE event 成本仍高於 native decode 每步產出 2 個 token。

375 ms / 24 step = 15.6 ms，與給定的 batch-2 stock 數字 15.13 ms 相鄰。31 層 × layer 1 的 2-row paired 422 µs = 13.1 ms，independent 的 530 µs × 31 = 16.4 ms。這只說明單層重播與「約一層一次 grouped GEMM」的加總同量級。

## 假設

C4 剩下的差距主要來自 verify token 變多之後的 grouped MoE，而不是 draft extend（3.3 ms）或已經用額外 slot 壓到約 11 ms 的 pipeline 等待。接受長度若在 C4 下降，這個歸因要改。

暖機後 tactic 持平，是單層、同一組 routing 連續重播數百次的結果。全模型每一層的 expert 不同，HBM 行為可以不一樣。這份掃掠不能證明線上 routing 沒有更快的合法 tactic，只能證明目前這次暖機掃掠沒有可留下的小 batch 勝出。

TP2 與 PP2 都是把模型切到兩張 GPU。TP2 不會把「每步 MoE 權重讀取量」再減半一次；它把每層 GEMM 切開，並換成每層三次 all-reduce。EAGLE 的 verify 加寬在 TP2 上仍會打到兩張卡。

## 依 collective 結果決定的引擎改動

先把預檢的 `median_gpu_us_per_call` 當成下界。能支持 TP2 的讀法，是單次、前後有計算的 collective 延遲；16 次背對背的商數只用來排除明顯太慢的情況。186×L 若已經到十幾毫秒以上，就不要為 TP2 改引擎。

若保守的 L 仍使 186×L 遠小於 37.7 ms 這個 batch-2 尾段 span，下一筆實驗是未改動的 stock SGLang TP2：同一條 QSFP、BF16 KV、decode CUDA graph bucket 1/2/4、CUTLASS、同一套固定 token 工作負載。記錄 C1 與 C4 的吞吐和 TTFT、實際 socket 路徑、trace 與 graph 有沒有 replay、客觀題，以及與 PP2 分開的盲測開放題。Native graph、overlap 這一類選項要同時給 stock。PP2 的 `AX_MINIMAX_PP_EAGLE3` relay 不能直接當成這個拓撲的 AX candidate；matched AX 跑在 stock TP2 數字已經存在之後，target 仍由 native verifier 確認。

若 collective 不便宜，就維持 PP2。下一筆引擎改動先不要做。先在現有 1-step PP2 EAGLE3 上記 C1 與 C4 各自的 accepted 與 proposed。只有在 C4 的接受長度仍然蓋不過 26.68 ms 對 15.13 ms 這段 verify MoE 膨脹時，才值得做成依 scheduler batch 切換：batch 1 繼續用已經測過的 1-step EAGLE3，batch ≥ 2 回到已經測過的 native decode。切換會改變 batch 形狀，額外 PP slot 已經示範過一次，所以要重跑客觀題。Stock PP2 的 graph、CUTLASS 與 PP overlap 維持原樣，當作對照。

不要 pin 這次掃到的 tactic，也不要改 NVFP4 權重格式。權重格式一旦改變，就要公開說明，並重做客觀題和盲測開放題；現有的 8/8 與 3/6、4/6 不能沿用。
