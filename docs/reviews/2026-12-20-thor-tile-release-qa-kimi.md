## 判定

- **Qwen4：符合現有嚴格條件時自動啟用**，保留 `AX_THOR_BF16_TILES=0` 退出。依據是主要 paired series 的 32 次 cold launches，而非較早的單組 pilot：16 組比較在 fixed、refill、C1–C8 streaming 全部加速；數值題完成率提升 **1.49–6.72%**，串流提升 **1.74–8.47%**。全部 **2,816** 數值及 **1,152** 串流序列、verification counts 均一致，數值序列亦符合 target-only reference。`qwen4_tiles()` 的效益足以抵銷維護成本。
- **Tendem：移除 serving option。** 四組 paired launches 中，八客戶串流 **−0.36%、0/4 勝**，refill **−0.39%、0/4 勝**；其他變化介於雜訊。雖然 **1,728** 串流及 **1,408** 數值回覆與各自 control 一致，兩臂仍只有 **12/88** 符合 target-only。profile 解釋了無效原因：C8 的 BF16 時間雖減少 **5.53 ms**，原本 **7.65/7.73 ms** 已與 CUTLASS 重疊，joint span 反增 **0.88 ms**（`REPORT.md`「Why Tendem kernel gains did not reach clients」）。

最小重現方案：刪除 `AX_TENDEM_BF16_TILES` 的 planner/plugin/launcher 分支，僅保留五條 `tendem_tiles`、直接 `_install_backend(..., tendem=True)` 的 benchmark-only patch，以及 `tests/gpu_thor_bf16.py --tendem`；paired HTTP/profile receipts 繼續作對照。

## 三項 gate／測試

1. `defaults._plan_thor_bf16_tiles()` 只在目前已驗證的模型、寬度、後端與 runtime hashes 完全符合時預設開啟；測試明確 `0`、互斥旗標及 fail-closed fallback。
2. 改預設前重跑 `gpu_thor_bf16.py` 的 eager/graph bitwise、padding/layout fallback，再跑四組 cold-start HTTP：4/8 slots、寬度 4/8、normal-EOS 品質與 target-only digests、verification counts、TTFT，以及 mixed/sampled、cancellation。
3. Tendem 僅在新 profile 顯示 **joint span 實際縮短**，且同協議 paired HTTP 提升至少 **1%** 時重新考慮。

**殘餘風險：** 結論綁定 20-SM SM110、指定 PyTorch/Triton/SGLang 原始碼及已測流量；升級或新請求組合必須重新取得 bitwise 與端對端證據。
