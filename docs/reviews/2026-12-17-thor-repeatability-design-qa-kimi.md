**建議：暫不公開為 `stable`；完成因子拆分並通過下列門檻後，再提供實驗性 opt-in。** 介面可用 `run_tendem_thor.sh serve 8 stable` 與 `doctor 8 stable`；原 `serve 4|8` 保持為回退命令。

**可重現問題**

- 目前診斷同時改變確定性設定與節點政策。自動選擇 Triton 才會連帶產生 `2:32,5:16`；明確指定 Triton 會使自動候選失效，因此全 32 nodes 是另一項變更（`defaults.py:689-697`, `defaults.py:1120-1123`）。所以 C8 的 23/24 streamed、21/24 fixed 不能單獨歸因於 deterministic inference，也尚未達到完全重現。
- 節點數依實際 replay 的 graph batch size 選擇，可能受 padding 影響，而非只看請求數（`ax_chain.py:469-479`, `ax_chain.py:850-882`, `policy.py:37-52`）。穩定模式應明確固定 32 nodes，不能依賴「指定 Triton 會停用表格」這個副作用。
- 現行組態確有並行差異：自動表與固定 32 在 C8 streaming 僅 9/72 相符（`REPORT.md:560-566`）；持續服務後續 1,944 次請求有 87 次不同（`REPORT.md:834-840`）。

**曝光門檻**

1. 以相同 Triton、DeepGEMM=0 做 deterministic × 自動/固定32 的 2×2 對照；每臂至少兩次冷啟動、ABBA 順序。72 個未見提示在 C1/C4/C8、streaming/fixed、雙向客戶順序下，跨重啟及跨並行對 C1 均須 72/72 token-ID 相符。
2. 記錄 B1–8 實際節點與 graph，覆蓋完整及稀疏 decode-graph sizes、B4/B5 邊界，以及 sampled/grammar/logprob 的 chain fallback。
3. 28 次持續 passes 全匹配、零客戶錯誤且 pool 復原；數值品質不降，並建議吞吐回歸 ≤5%、p95 TTFT ≤10%。

穩定模式應明確組合 deterministic、Triton、DeepGEMM=0、固定32；僅在未設定時補值，衝突的明確設定則拒絕。另需修正 doctor：自動 replay 目前仍被 `requested=False` 顯示成「set AX_GDN_CHAIN_REPLAY=1」（`doctor.py:261-266`, `doctor.py:351-352`）。

**Qwen4 positional controls 未見靜態回歸。** 清除繼承值、獨立 backend/slot、非法參數及 benchmark 順序均有測試（`run_qwen4_5090.sh:12-34`, `test_qwen4_optuna.py:47-100`, `test_qwen4_optuna.py:153-182`）；明確 target attention 與 DeepGEMM override 也會保留（`defaults.py:173-180`）。其跨寬度、槽位與 C1–8 全匹配不能直接外推至不同模型/runtime 的 Tendem。依要求僅審閱，未執行測試。
