我先依指定順序讀維護邊界、外掛入口與熱路徑原始碼，再對照報告裡已量測的數字，判斷 Rust 與組合語言是否值得投入。

基準 `194721900035` 與所讀檔案一致。Rust 主機擴充、CPU 組合語言與手寫 SASS 都不值得為這份 SGLang 外掛的速度投入；inline PTX 只在 Triton 寫不出、且會進預設路徑的指令上已經用過，沒有再擴的量測依據。

`pyproject.toml` 只宣告 Python 外掛（`sglang==1.0.0`，進入點 `plugin:register`）。2026-11-17 的維護邊界把排程、記憶體、kernel 與取樣留在執行它們的後端；既有 Rust core 只承接已接受前綴與切 token 規則，供 MLX 與樹驗證共用，兩邊互不 import（決策第 5 點、第 35–41 行）。`plugin.py` 的 `register` 在掛 hook 前驗證設定，樹工人等 server args 解析後才安裝。

初始化是 `defaults.plan` 與各 `install`。擷取是 `BatchedLatticeBuilder` 的 CUDA graph（`ax_btree.py` 第 220–224、268–269 行）以及 chain、GDN prefill graph。重播是 `graph.replay()` 與 SGLang graph runner。`beam_tree_batched` 是 GPU tensor。留在 CPU 的是適應性策略、prefill 的 numpy 表（`ax_gdn_prefill_graph.py` 的 `host_tables`）與偶爾的 `.tolist()`。GPU 工作是 Triton snapshot、tree GDN、mask 與 FlashInfer。`record_nodes` 用 non-blocking copy 與 event；註解寫明 Thor 上每輪讀回會把輪次拉長約 4%，十幾個小 tensor 約 0.4 ms，兩請求一輪約 115 ms（`ax_chain.py` 第 207–220 行）。`AX_DBG`、`AX_CHECK` 與大量旗標是診斷或選用路徑。

Rust 不值得為速度再做一份主機 runtime。可計時的主機工作已被 graph 吃掉，或每 16 輪才讀回。契約 oracle 已規定放在既有 Rust 儲存庫。

CPU 組合語言不值得。Thor 適應性段落裡，32／16 節點輪次是 113–170 ms（兩到八請求，已量測）；0.4 ms 的計數不到一個百分點，而且多半是 Python 啟動 GPU op。RTX PRO 6000 重用 FlashInfer plan，八用戶端彙總 −1.45%，單一順序 −0.11%（`rtx_pro_6000_plan_reuse`，已量測）。

Inline PTX 僅限 Triton 表達不了的指令。`ax_norm_fp4.py` 第 32–49 行已有 `rcp.approx.ftz` 與 `cvt.rn.satfinite.e2m1x2`。在 SGLang 0.5.23 的 B200 上它是選用：單一用戶端約 +4～5%，八用戶端 code 的請求時間由 0.264 s 升到 0.271 s，24 條裡 18 條輸出改變（`b200_gdn_prefill_break`）。SGLang 1.0.0 沒有再測。

手寫 SASS 不值得。fold 在 batch 1 從 8 欄到 32 欄都是 0.179–0.180 ms，64 欄變慢（同一 RTX 報告，graph 內 20 次）。0.5.23 寫 fold 已近記憶體頻寬。verify conv 的 Triton 把八請求 launch 從 11.9 µs 降到 5.0 µs，端到端請求時間再降 1.0／0.1／2.7%，單一用戶端變慢 0.4–0.6%，所以少於四請求仍用 SGLang kernel。這些是單次 launch 或舊版端到端，不是 1.0.0 的可加速比例。

最有力的反例在現行版本。MiniMax M2.7、SGLang 1.0.0、Thor PP2：rank 0 等 pipeline 輸出的中位數從 99.5 ms 降到 11.2 ms 之後，尾端 batch-2 的 target step 仍是 48.5 ms 對 47.0 ms，C4 仍比該次較快的 stock 慢 23.3%（`minimax_thor_speed` 的 PP2 段）。那段等待含另一 rank 尚未做完的工作。同報告寫 CUTLASS 約 375 ms，是 726 ms 加總 kernel 時間的一部分，並註明加總不是 wall time，也不是 GPU 閒置。Thor 樹輪 GPU 忙碌 93.7%／99.6% 同樣不能換成加速比例：profiler 拉長主機，空檔落在下一輪的 `flashinfer plan`（「One tree round」）。

若還要動程式，優先兩處，而且都不是換語言。第一，`fc1_branch64.py` 第 42–43 行：batched tree 每輪 `prefix.detach().to('cpu')`。單請求路徑已由 `ax_fast.py` 拿掉這次同步。Thor 上同類每輪讀回曾把 32-node 輪次拉長 3.6–4.2%（適應性段落，已量測，舊版）。第二，只有在 1.0.0 的 wall-time 追蹤把樹 kernel 與 snapshot 從 GEMM 分開、且份額穩定之後，才改 `fc1_fused.py` 的 `snapshots`（第 98–120 行），用 Triton。0.5.23 的 Thor 追蹤裡 FP4／FP8／BF16 GEMM 約 42＋34＋15 ms，樹 kernel 與 snapshot 約 6 ms；profiler 在場，這只是假設性上限。

可翻案的實驗要在 `194721900035` 與 `b200_sglang_v1_speed` 的協議上做。該次 SGLang 1.0.0、`AX_GDN_PREFILL_GRAPH=0`，C8 replay +20.87%、tree 對 stock block 16 +35.37%，是整條路線的差。分開量「主機純計算」與「等 GPU」。主機純計算要穩定超過同次啟動的伺服器散佈（Thor 約 1.0–1.6%）才重開 Rust 或 CPU 組合語言。PTX／SASS 要同時滿足：CUDA graph 內該 kernel 偏離 roofline，以及它佔端到端請求時間的比例；fold 那種 8 到 32 欄持平就停。0.5.23 的約 19 ms host launch（`b200_gdn_prefill_graph`）與每 token 加總微秒不沿用。

正確性沿用既有閘門：單用戶端 greedy 24／24 與對照相同；`AX_CHECK` 比對 mask；Rust corpus 只核對第一個不符、bonus、EOS 與 budget cut，不證明跨裝置數值相同（決策第 37–40 行）。新的 FP4 轉換要重跑 teacher-forced regret（Thor 報告以 0.5 nat 計），因為 `AX_NORM_FP4` 已讓速度與輸出一起變。節點數政策會改輸出，與 kernel 改寫分開記。
