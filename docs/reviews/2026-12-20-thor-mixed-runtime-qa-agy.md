### 1. 阻擋合併的具體問題
**已證實問題：**
- [defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py) 的 `_plan_mixed_selector`（第 746 行）：啟用 `AX_GDN_CHAIN_REPLAY=1` 時直接呼叫 `drafter.get("quantization_config")`。若未指定草稿模型路徑或 `config.json` 無法讀取使 `drafter` 為 `None`（例如 `doctor` 或早期驗證），會拋出 `AttributeError` 而非 `LaunchConfigError`。最小修正：改為 `(drafter or {}).get("quantization_config")`，並在 `ax-engine-sglang/tests/test_dflash_mixed.py` 補上 `draft=None` 配對 replay 的測試。

**需查證風險：**
- `benchmarks/sglang/check_tendem_mixed.py` 的 `sampled_control` 與 `ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py`（`wrap_selector`）：`tpfMixOn8_0` 與 `tpfMixOff8_0` 在純採樣控制組出現 `0/72` 一致。雖然 `ax_dflash_mixed.py` 在非混合批次（`not mixed`）直接回傳原生結果且裝置層未改動 Philox 狀態，但本地無 SGLang 上游 `accept_sampling` 實作，尚無法證實 `torch.rand` 是否忽略 `sampling_seed` 而受前序 `audit()` 驗證次數差異（7,274 vs 7,270）影響。
- `SamplingBatchInfo` 旗標（`is_any_greedy` / `is_all_greedy`）在跨 chunk prefill、grammar、logprob 與長時間槽位輪替下是否始終與 `top_ks` 同步，本地無上游排程器程式碼，仍屬待驗證風險。

### 2. 量測區分能力、缺失對照與合併條件
- **同一次 selector 呼叫**：可區分。`ax-engine-sglang/tests/gpu_dflash_mixed.py` 在相同輸入與 RNG 狀態下完成 9,400 對檢查且差異為 0，但僅涵蓋合成 logits 與模擬 worker。
- **伺服器 RNG 歷史**：**無法區分**。`check_tendem_mixed.py` 將 `sampled_control()` 置於 `audit()` 之後；因 Off 組在混合批次發生 greedy 分歧，兩台伺服器進入 `sampled_control` 時已累積不同驗證次數與全域 RNG 歷史，導致 `0/72` 雜湊不匹配。
- **路由切換**：可區分。`results/thor_nvfp4_hotpath/REPORT.md` 已獨立拆解 tree↔chain 切換與平手規則（強制 chain 167/192、加規則 192/192；保留 tree 加規則僅 18/192），且 `bench_thor_sustained.py` 的 `is_tendem_chain` 鎖定 `DFLASH` 與 `enable_linear_replayssm_spec`。
- **目標模型一致性**：可區分。鏈式 C1 與 tree 及純目標（AR）僅 `2/24` 一致，此設定僅保證與鏈式 C1 自我一致，不代表 AR 等價。
- **效能回歸與可比負載**：`docs/reports/data/2026-12-17-thor-nvfp4/validation.json` 顯示孤立 selector 在 batch 4 / 8、width 8 增加 9.1% / 8.2%（1,627.7→1,776.3 / 4,006.1→4,333.4 µs）；端到端 `all_mixed` 僅差 −0.41%（174.21 vs 174.92 tok/s），而 `plain` 的 −4.20% 夾雜了 Off 組輸出分歧與驗證次數差異（1,990 vs 2,035）。評估回歸須使用**純 greedy 或同輸出／同驗證次數**負載。
- **最重要缺失對照與合併條件**：(1) 以全新伺服器與相同請求歷史重測 `sampled_control`，確認 `0/72` 是否全由 RNG 歷史偏移造成；(2) 補齊 `tendem-mixed-release.json` 的 4 槽與第二組 8 槽配對；(3) 修復 `drafter is None` 並完成跨 chunk、grammar、logprob 與長輪替測試。

### 3. 可延後改善與接受／不接受理由
- **可延後改善**：`check_tendem_mixed.py` 增加獨立冷啟動純採樣模式；降低混合批次額外 `torch.argmax` 約 8–9% 孤立開銷（端到端影響極微）。
- **結論（暫不接受合併，條件滿足後可接受）**：此為明確 opt-in 的實驗性選項（`run_tendem_thor.sh` 的 `serve [4|8] mixed`），不影響既有樹狀吞吐與純 greedy 確定性路徑，且將混合批次 greedy 一致率從 167/192 提升至 192/192。但在修復 `drafter is None`、以對照實驗釐清 `0/72` RNG 歷史差異及補齊其餘配對測試前，不建議合併。
