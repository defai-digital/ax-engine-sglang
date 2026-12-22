**建議：測試一個狹窄、明確 opt-in 的例外**，不要全面解除 deterministic 排除。目前 planner 明確拒絕此組合（`ax-engine-sglang/ax_engine_sglang/defaults.py:834`），launcher 也拒絕繼承的 vocabulary override（`benchmarks/sglang/run_qwen4_5090.sh:22`）；這兩項預設保護應保留。

**最小設計**

新增明確語法，例如：

```bash
thor-deterministic triton 8 subset
```

只有此形式設定 `AX_QWEN4_STABLE_HC=1`、`AX_DFLASH_DRAFT_VOCAB=1`，並固定 FlashInfer target、Triton draft、width 4、八 slots、bounded prefill。未加 `subset` 時，現有 deterministic shortcut 維持 HC/subset 關閉；繼承的非零 `AX_DFLASH_DRAFT_VOCAB` 仍直接拒絕。`ax-tune` 與 verified profile 不改變。

Planner 採 allowlist：僅接受 Qwen4 NVFP4、DFlash2、單一 SM110、native DFLASH、明確 deterministic inference，且排除 on-policy target；width、slots、前後端、prefill buckets 任一不符即拒絕。width 8 待獨立量測，其他 backend 組合不类推。

**已觀察**

兩次 ABBA 結果顯示 subset 約提升 C1/C4/C8 **3.1%／2.0%／1.0%**；288 份輸出逐 prompt 符合先前四-slot deterministic reference。現有實作已有 greedy、grammar、最近 64 token 的 full-head fallback，以及 graph key、配置池、FlashInfer plan、Triton buffer 與 BF16 weight storage 生命週期檢查（`ax_dflash_draft_vocab.py:47-59,171-244,345-364`）。

**假設**

收益可能來自較小的 draft projection；完整 target verification 與 retained-view 投影可能解釋輸出一致性。這些觀察不構成 AR parity，也不證明其他寬度、backend 或 BF16 logits 在所有 batch-invariant matmul 下完全一致。

**驗收門檻與回退**

未見過的 holdout 再做兩組冷啟動 ABBA：全部 token 必須符合 full-head deterministic reference；C1、C4 各至少快 2%，C8 回退不得超過 1%。任一 token 不符、graph/buffer/storage 守門失效、fallback 選錯，或未達速度門檻，即撤回例外。

**最高風險與否證測試**

最高風險是 full/subset CUDA graph 切換使用過期共享 metadata 或 weight storage。具體否證測試：在 B1–B8 混合 eligible、含排除 token、sampling 與 grammar 請求，反覆 full→subset→full 並重啟；任一 bracketing full-head hash 或最終 token 與全詞彙控制不同，就否證此支援建議。
