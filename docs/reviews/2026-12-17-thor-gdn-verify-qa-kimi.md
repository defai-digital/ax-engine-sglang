**建議執行。** 30 個 recurrent updates 佔 target kernel sum 的 **14.9%**（10.06/67.48 ms），有足夠量測價值；但只能透過外部 harness 改 launch 參數，Triton kernel 與 plugin 保持原樣。

最高風險是誤用現有 ring 路徑作證據：`ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py:83-89` 明確要求 `cache_ring`，且排除有 `intermediate_states_buffer` 的呼叫，與本次 dense snapshot verify 相反。

最小代表性 probe 應覆蓋：

- SM110、batch 1–8、width 4、chain，`retrieve_parent_token=None`；K=V=128、H=16、HV=32，BF16 q/k/v、FP32 state/snapshots。
- BV32/1-warp 原生組對照 BV16、BV8、BV4；相同輸入的獨立 clone，比較輸出及**每一層、每一步全部 snapshot 的位元**，並確認 initial state 未變。
- eager 與 CUDA graph、亂序 slot、多個 seed；production 使用的 packed-decode beta rounding 模式必測，兩種模式都可能 dispatch 時則都測。
- 現有 `gpu_gdn_recurrent_check.py:26-31,68-83` 的逐 bit 方法可借用，但其 HV=48，且 `:106` 沒有 batch 8/width 4，不能直接視為本次驗收。

**三種假陽性：**

1. **只比最終輸出**：輸出相同仍可能 snapshot 或 accepted-state 不同。以原生 BV32 為主參照，逐 snapshot 比較，再檢查接受節點 commit；unpacked decode 只能作輔助，且必須匹配 beta rounding。
2. **量到錯誤路徑或 shape**：記錄每次實際 dispatch，斷言 dense、非 ring/tree、無 parent、HV=32，並覆蓋真模型全部 30 層。
3. **速度來自 JIT、時脈或服務排程**：各 variant 分別預熱，ABBA 重複量測 graph median；HTTP 採成對冷啟動、反向 concurrency 順序，同時要求 token IDs、verification counts、tokens/verify 相同。

**Go/no-go：** 任何輸出、snapshot、persistent/accepted state 位元差異即 no-go；SM100 的 BV4 警告不能外推為 SM110 安全。数值全過後，至少要求 recurrent median 降低 **20%**，且 C8 HTTP throughput 成對提升 **≥1%**、TTFT 變化不超過原生啟動噪聲，否則不值得增加 dispatch。

若過關，最小範圍是新的獨立 opt-in flag，只限此 SGLang 版本、SM110、上述精確 shape/dtype、batch≤8、width 4、dense FP32 snapshot verify 及已驗證的 beta 模式；其餘全部保留原生 BV32。
