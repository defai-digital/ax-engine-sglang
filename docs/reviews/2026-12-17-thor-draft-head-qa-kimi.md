**建議**

有條件推進為實驗性 opt-in，暫不預設啟用。題述 SM110 結果約 **+3.0%**、24/24 輸出一致，值得保留；但既有報告顯示接受率下降可能抵銷投影收益（`results/dflash_draft_vocab/REPORT.md:224-248`），仍需重複 A/B。

**原始碼可確認的高風險點**

- 目前全域要求 GDN replay（`config.py:361-362`），而 Qwen4 launch 在 `defaults.py:858-879` 提早返回；與「獨立於 replay」不符。
- 新舊圖 API 不相容：目前固定接收並位置轉發 `stream_idx`（`ax_dflash_draft_vocab.py:199-229`）。新簽名下會錯位或直接 `TypeError`。
- `dflash._radix_topk` 與 `args.enable_pdmux` 均直接存取（`ax_dflash_draft_vocab.py:151,185`）；指定 Qwen4 builds 會分別產生 `AttributeError`。
- FlashInfer plan wrapper 共用、graph pool 分離是必要的既有修復（`ax_dflash_draft_vocab.py:188-222`）；先前替換 plan buffers 曾出現 CUDA 700。僅靠註解不能證明每次 replay 前 metadata 都正確刷新。
- Tendem/Lattice 直接呼叫 `candidate_topk(..., with_partition=True)`（`ax_lattice.py:86`），繞過 `compute_candidates` 的 subset 映射。若直接替換共享 `lm_head`，還會改變 target/verifier，並破壞 partition/LSE 語義。

**最小相容設計**

用 `inspect.signature(...).bind` 正規化舊、新 `capture_one_shape`／`_make_graph_key` 參數，保留原 positional/keyword 呼叫，僅覆寫 `variant_label`；top-k 安裝時解析 `_radix_topk` 或 `radix_topk`，PDmux 改用 `getattr(..., False)`。

初版僅允許 SM110、Qwen4 native DFLASH、TP/PP/DP1、width 8、FlashInfer，且兩個旗標同開。拒絕 LoRA/PDmux、ragged/attention variants、tree/Tendem/Lattice；舊 GDN replay 路線維持。保留獨立 packed head，target vocab、head storage 與 verifier 不變。

**具體驗證**

- **CPU：** mock 兩代簽名的 positional/keyword capture/key；測試 top-k alias、缺少 PDmux、launch 拒絕項、history 截斷/回填，以及 mixed greedy/sampled 整批選 full graph。
- **裝置：** BF16 retained logits/top-k 與 global-ID 映射逐位一致，target full-vocab logits 不變；舊 NVFP4 路線回歸。對 batch 1–4 交替 full→subset→full，改變 seq-len/KV metadata，驗證 plan cache 刷新且無 CUDA 700。加入 excluded token 後 64-token fallback、同批 greedy＋sampled、grammar/extend，核對圖計數及 full-head 輸出。
- A/B 工具須先解除固定 `replay8` 與 replay server 斷言（`ab_dflash_draft_vocab.py:23-43`）；現有 sampled 測試僅覆蓋單一請求（`:126-138`）。
