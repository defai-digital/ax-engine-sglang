**判斷**：測試無足以推翻結論的數字錯誤，報告亦未混淆端到端吞吐量、每請求驗證率（`request_verifications/s`）與硬體核心速度。數據支持在 Jetson Thor（SGLang 1.0.0、Qwen3.8-27B NVFP4 + DFlash2、32-node Triton 樹驗證）部署新版 AX：C8 連續串流吞吐提升 **+7.77%**（162.81→175.45 tok/s），但輸出不可重現（僅 686/960 完全一致）且短回覆首字延遲（TTFT）可能惡化。

**三個可定位的問題與修正**：

1. **統計推論與外推範圍過窄**：[compare_27b_restarts.py](../../benchmarks/sglang/compare_27b_restarts.py#L56-L65) 僅對同兩台主機的重啟配對做分層重抽樣（[restarts.json](../../docs/reports/data/2026-12-14-thor-tree-verify/restarts.json#L43) 每主機 6 對；[tree-core.json](../../docs/reports/data/2026-12-14-thor-tree-verify/tree-core.json#L45) 與 [tree-core-fixed.json](../../docs/reports/data/2026-12-14-thor-tree-verify/tree-core-fixed.json#L4) 僅 4 對），未校正多重比較，且提示詞僅重複 10 或 8 條。**修正**：將 95% 區間明確限定為「固定提示詞與同硬體的重啟變異」，勿外推至其他流量或機型。
2. **自動選擇（`auto`）事後剔除首對**：[REPORT.md](../../results/sglang_v1_tree_thor_2026-12-14/REPORT.md#L110-L122) 在見及首對 C8 落差（+1.52% vs +7.77%）後補測並排除首對，且批大小 5–8 改用 16 節點樹使增益降為 +4.31%。**修正**：補列納入首對的敏感度結果，並將 `auto` 單獨標為不同樹寬基線。
3. **固定批次與短回覆 TTFT 的部署誤讀風險**：固定批次等待最慢成員（C8 僅 136.6 vs 175.45 tok/s）且僅每主機 1 對；而 `restarts.json`（`stream_C8_tokens8_requests20`）中位 TTFT 反升 16 ms（372→388 ms，配對 +1.89%）。**修正**：固定批次僅作同輸出因果校驗，不可作線上吞吐指標；對 TTFT 敏感的服務須先重放實際到達分佈。

**對採用 Rust 的意義**：在現有小快取與 ≤8 併發下，Rust 前綴快取僅省約 0.04% 用戶端時間、固定批次吞吐僅差 +0.02%（[REPORT.md](../../results/sglang_v1_radix_core_thor_2026-12-14/REPORT.md#L5-L12)），目前證據不支持為此改採 Rust，應維持現有預設配置並在未來剖析顯示索引為瓶頸時再重估。
