### 最可能機制與決定性控制

主因是**整批 verification route 切換**。`policy.py:24`、`ax_chain.py:271` 只在全 greedy 批次選擇 batched tree；任一 sampled 請求出現，所有列便改走 SGLang DFlash chain。`fc1_branch64.py:102` 的 fused tree/state commit 與 chain replay 並非數值等價；`REPORT.md` 已顯示兩條路線各自可重現，卻只有極少 C1 輸出相符。Sampled peer 離開後再切回 tree，因此長壽 greedy survivor 在每波完成或斷線後改變，符合此機制。

既有 day-0 修正 `ax_dflash_mixed.py:24` 只修正 chain selector 內 greedy 列的並列最大值規則，不能修正跨路線差異；`config.py:257` 也明確禁止它與 tree、chain replay 組合。

便宜控制：以相同設定新啟 **全 chain（`AX_TREE=0`）**，建立自己的 C1 基準，重跑四種 sampled companion、提前結束及斷線輪替。若全部穩定，即確認 route switching；若仍漂移，才需量測 chain 內 selector 並列與接受長度。

### 建議的有界補救

目前先列為明確限制。需要修正時，首選 **opt-in greedy/sampled 分流 admission**：同一 worker 可交替服務，但不得共批；獨立 HTTP queue 本身不足。這保留 greedy 的 tree 路線及 sampled 的原生參數、selector、RNG 和 acceptance。

代價是批次利用率下降、排隊延遲及公平性問題；須有防餓死策略。另一選項是全 chain profile，但必須建立新 C1 基準，不能宣稱保留現有 tree 輸出或 target-only parity。任何 hot-path 修改前，都應先提出逐輪 route 證據、完整 greedy 序列相等、sampled-only 回歸及 recurrent-state/取消恢復證明。

### 紅線與最小測試矩陣

- 不得直接放寬 `AX_DFLASH_MIXED_GREEDY` guard、改變 sampled 隨機抽樣，或把內部可重現宣稱為 target-only 相等。
- `check_qwen4_mixed.py` 的設定 guard 不承認 FC1；繞過它時必須另行斷言 deterministic、固定 32 nodes、Triton、chain width 8 及實際 route。
- `check_stream_reuse.py` 預設不要求完整輸出相符；此情境必須啟用 exact 檢查。

最小矩陣：八槽全 chain 診斷一次；候選方案在八槽跑 C1、greedy peers、四種 sampled peers、雙向順序、完成與斷線輪替、事後 C1/KV 恢復。四槽跑 sampled、提前結束及斷線縮減版。兩者都加固定 sampled-only 批次回歸；分流方案另記錄任何 live greedy 不得出現 tree→chain→tree。
