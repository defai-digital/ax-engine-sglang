**結論：無阻塞性正確性或記憶體安全問題。** 建議維持 `AX_GDN_TREE_INVERSE` 與 8-slot 即時準入為 **預設關閉（opt-in）**。

### 已確認的檢查結果（無阻塞問題）
- **別名與邊界（[fc1_block_inverse.py](../../ax-engine-sglang/ax_engine_sglang/fc1_block_inverse.py#L87-L121)）**：`_invert_rows` 以 `tl.static_assert(N == 16 or N == 32)` 鎖定大小，每個 program 獨佔單一 `N×N` head 矩陣（`P += tl.program_id(0) * N * N`）。所有讀取（`_diagonal_rows` 與 `load_block(P, N, 1, 0)`）皆在 `store_block`（`L111-114`）之前，`bi * 16 + i < N` 與 `r < 16` 均無越界。
- **捨入與 `-0.0`（[fc1_block_inverse.py](../../ax-engine-sglang/ax_engine_sglang/fc1_block_inverse.py#L94)）**：保留 `-(tl.load(...) + 0.0)`，對齊舊版 `diagonal_inverse` 中 `-tl.sum(...)` 將 `-0.0` 轉 `+0.0` 再取負的語意。
- **閘控與回退（[config.py](../../ax-engine-sglang/ax_engine_sglang/config.py#L228)、[ax_gdn_verify_tiles.py](../../ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py#L63-L70)、[fc1_fused.py](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L80-L81)）**：`AX_GDN_TREE_INVERSE` 預設 `False`；`tree_gdn_launch` 復用 `tree_finish_launch` 嚴格限定 SM110、`nodes in (16, 32)`、`1 <= batch <= 8` 與固定形狀/dtype，64-node 與其他 GPU 自動走舊路徑，關閉環境變數即可回退。
- **8-slot Thor 選項（[run_qwen4_5090.sh](../../benchmarks/sglang/run_qwen4_5090.sh#L24-L46)、[ab_dflash_draft_vocab.py](../../benchmarks/sglang/ab_dflash_draft_vocab.py#L50-L51)）**：`thor-deterministic` 強制 `QWEN4_TUNE_SLOTS=4`，未受 8-slot 影響。`slots=8` 啟用 `--min-free-slots-delay 1` 會隨請求完成動態重組批次，屬非確定性吞吐選項；且 `run_qwen4_5090.sh:46` 將 `--max-total-tokens` 倍增至 `16384` 而維持 `--mem-fraction-static 0.60`。

### 驗證缺口與假設（附最小修正）
1. **（已確認）[bench_tree_finish.py](../../benchmarks/sglang/bench_tree_finish.py#L60-L171) 覆蓋缺口**：`check_inverse`（`L87-121`）使用 `view(torch.uint8)` 逐位元比對，可抓出 `-0.0`、denormal 與錯誤反矩陣；但 `verify_layer`（`L60-74`）未回傳 `X` 本身，且僅跑 8 層隨機輸入，未涵蓋 `_snapshots`。[test_gdn_verify_tiles.py](../../ax-engine-sglang/tests/test_gdn_verify_tiles.py) 僅為 CPU mock 閘控測試。
   - **最小修正**：`compare_inverse=True` 時讓 `verify_layer` 一併回傳 `X` 做逐位元比對。
2. **（假設）CUDA 13.0 `ptxas` 編譯行為**：`_invert_rows` 跨 warp 讀寫順序依賴 reduction/`tl.dot` 隱含同步，且 `+ 0.0` 可能被編譯器折疊。
   - **最小修正**：在 `fc1_block_inverse.py:111` 前加 `tl.debug_barrier()` 或檢視 SASS 確認 `bar.sync` 與 `+ 0.0` 未被折疊。

### 裝置端待驗清單
1. 兩台 Thor 上執行 `bench_tree_finish.py --compare-inverse`，確認 16/32 節點 × B1–8 逐位元零差異。
2. 48 層真實管線含 `_snapshots` 逐位元比對，並以 `nsys` 驗證反矩陣與端到端延遲未退步。
3. `slots=8`（`--min-free-slots-delay 1`）在 `--mem-fraction-static 0.60` 下確認無 OOM，且對比吞吐時區分 `refill`（動態批次）與 `batch` 模式。
