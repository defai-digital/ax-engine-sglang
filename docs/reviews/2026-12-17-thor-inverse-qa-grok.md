沒有阻擋合併的正確性問題。直接列載入與八槽 admission 都應維持 opt-in；前者預設關閉，後者只作吞吐量選項。

**Inverse（`AX_GDN_TREE_INVERSE`，預設 false）。** 每個 program 獨佔一個 head（`fc1_block_inverse.py:105-114`）。`_diagonal_rows` 與 `load_block(P, N, 1, 0)` 都在任一 `store_block` 之前；N=32 的四塊寫入互不重疊。列位址 `(bi * 16 + i) * N + bi * 16 + r` 在 N=16/32、i=2..15 時落在 `N²` 內。`invert_blocks`（`:117-121`）只在 `direct_rows` 且 16/32 節點時換 kernel，warp=4、stage=1 不變；64 節點仍走 `invert64`。`tree_gdn_launch`（`ax_gdn_verify_tiles.py:63-70`）在旗標關閉、非 SM110、或形狀不符 `tree_finish_launch`（`:50-60`）時不傳 `direct_rows`；只開 inverse 時不改 `BV` / `finish_warps`。`fc1_fused.py:195-229` 以關鍵字傳入，兩條呼叫端預設都是舊路徑。

`-(load + 0.0)`（`:94`）是對舊遮罩求和「先加 +0 再取負」的對應寫法。是否被 ptxas 折掉，以及 store 前是否已有 CTA barrier，仍是假設。若 SASS 沒有 `add.f32` 零或沒有 barrier，最小修法是在 `:111` 前加 `tl.debug_barrier()`；加零仍被刪掉就停用此路徑。

**裝置比對抓得到錯結果。** `--compare-inverse` 以 uint8 逐位比較兩份逆矩陣（`bench_tree_finish.py:104-120`），含全 `-0`、`±2^-149`、下三角與稀疏；並比較兩條 kernel 的 `out`、keys、values、gains（`:164-171`），涵蓋鏈、星、隨機樹、slot `-1` 與衰減下溢。有限位元不同會失敗。CPU 測試只鎖 launch dict（`test_gdn_verify_tiles.py:40-63`）。參考值非有限時會在比較前丟出（`:166-167`），仍是失敗，但看不出候選結果差在哪；最小修法是錯誤訊息同時附上兩邊的位元差異。

**八槽。** Thor `ax-tune` 且 `QWEN4_TUNE_SLOTS=8` 才加 `--min-free-slots-delay 1`（`run_qwen4_5090.sh:110-112`）。`thor-deterministic` 強制 4 槽且拒絕 draft vocab（`:12-29`），不會帶這個旗標。4 槽的 KV 上限仍是 8192。Admission 會改變批次組成，輸出可隨排程變化，不能當逐 token 閘門。`ab_dflash_draft_vocab.py` 只在 8 槽時要求 server info 的 delay 為 1。

剩餘裝置檢查：兩台 Thor 用服務中的 CUDA 13.0 ptxas 跑 `--compare-inverse`；確認 SASS 保留加零與 store 前同步；48 層 greedy 逐 token 比對後再考慮預設開啟。八槽只核對吞吐量，並確認 deterministic 伺服器仍是 4 槽且沒有 delay override。
