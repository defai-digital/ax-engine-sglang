**建議保留 Qwen4 寬度 4 與 `32/64/128/256` prefill buckets，將短 QSA 改為明確 opt-in。** SM120 節點表 `2:32,4:16` 可保留在已量測的 Qwen3.8-27B NVFP4 效能配置，但應收窄自動啟用條件。我用 CPU `plan()` 重現了兩個範圍問題，其中一個會讓等價的 CUDA graph 設定選到不同樹形。

## A．`graph_hook` 的順序與回歸風險

**正常 Qwen4 DFLASH 路徑的順序正確。** `graph_hook` 在 `previous(server_args)` 前用原生 `declare_resolution` 宣告欄位，讓 SGLang 建立 `cuda_graph_config` 時就看見 buckets。這條路徑的 `plan()` 設定 draft KV、符合條件的寬度、prefill 與 admission 後即返回，沒有 MoE 或 tree 環境變數要提前生效。`resolve_attention()` 只對 SM110 tree 選 backend，與此路徑不重疊。後續 MoE／speculative hook 仍會清除 `get_config` 快取、檢查未解析的表並呼叫 SGLang，只有 `resolve()` 受 marker 抑制。實際 capture log 也確認新 buckets 生效。[Qwen4 規劃](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:787) · [hook 與晚期 `declare()`](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1179) · [實際 capture](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:103)

**Parity／verified／replay 分支也應維持延後驗證。** 早期 `_plan_qwen4_dflash()` 只驗證 KV 型別、必要時宣告 BF16，這個分支不設 `_ax_defaults_resolved`。所以原生 DFLASH 的 parity 限制，以及 GDN replay 對 dense 27B 的限制，仍會在晚期生效。顯式 prefill backend、bucket、cap、disable 及非空的 structured prefill 設定均有避讓，釘選 runtime 也實測保留了 cap 64 和 disabled backend。[早期分支](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1209) · [parity 限制](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:105) · [replay 限制](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:290) · [override 測試](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_defaults.py:197)

有三個具體風險值得處理。

| 優先度 | 觸發條件與後果 | 建議 |
|---|---|---|
| 高 | 5090 使用者只要明設任一 width 別名，即使填的是 `4`，`_plan_qwen4_width()` 也會在規劃 buckets 前返回。只指定 width 的啟動因此可能重新碰到已觀察到的 4,096-token capture OOM。報告中的 width-8 對照能啟動，是因為另有明設四個 buckets。[提早返回](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:178) · [OOM 對照](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:112) | 對已量測的 4／8 寬度，分別決定 width 與 prefill 預設。保留使用者的 width，也保留其明設的 graph 選項。 |
| 中 | `read_json()` 遇錯會回傳 `None`。若只有早期 target 讀取失敗，晚期讀取成功，晚期 `declare()` 只會回補 prefill-disable 或 decode max，無法把新的 prefill bucket 清單寫回已建好的 graph。若早期已辨識 target，但 drafter 或 capability 探測失敗，marker 又會使晚期略過重試。兩條路都可能靜默失去 5090 的顯存保護。[讀取與 marker](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1017) · [晚期回補範圍](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1186) | 整合測試加入早晚讀取結果不同的案例，驗收最終 `cuda_graph_config.prefill`。無法趕在 graph 建立前判定時，應讓日誌明確顯示 buckets 未套用。 |
| 中 | `0db4f6a` 的節點表保護只讀平面 decode graph 欄位。CPU 重現顯示，`cuda_graph_bs_decode=[1,2,4]` 會避開節點表，等價的 `cuda_graph_config={"decode":{"bs":[1,2,4]}}` 卻會啟用它，三個請求可能因補到 graph 4 而提早改用 16 節點。另外，無 NVFP4 標記的 27B 配置在 `(12,0)` 和 `(12,1)` 都會取得這張表。[graph 形狀檢查](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:617) · [SM120 啟用條件](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:996) | 從有效 decode graph 設定判斷 padding，並將自動啟用限於實測的 `(12,0)` 與 NVFP4。其他配置仍可手動指定。 |

另有一個較低風險的重試問題。`resolve()` 在 `plan()` 和 `declare()` 成功前就設 marker。一般啟動拋錯會終止，但若呼叫者捕捉例外並重用同一個 `ServerArgs`，第二次會直接略過規劃。marker 宜在成功套用後才設。目前正常路徑的早期 plan 不寫 env，所以沒有觀察到漏清快取的問題。未來若擴充這個分支，應一併測試 graph 步驟與晚期 hook 之間的 env 可見性。[`resolve()`](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:1073)

## B．有意義的輸出一致性門檻

我核對了兩個封存檔的 SHA-256，並依 prompt ID 重算 stock AR 的跨重啟差異。完整 128-token 匹配數是 **5090 的 0/72、PRO 的 0/96**，但 **168/168 對的第一個 token 都相同**。C1 首個分歧位置的中位數分別是第 8.5 與第 10 個 token，PRO C8 則提前到第 2 個。完整匹配率已落到零，前綴長度仍能辨別差異。SGLang 已記錄 batch shape 與浮點運算順序對輸出的影響，但本案在 C1、同一行程、相同前綴也出現過帶正 logprob margin 的排名翻轉，證據不足以把根因歸給 batching。[本輪封存與口徑](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:195) · [同前綴 probe](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_dflash2_followup/REPORT.md:61) · [SGLang 的確定性說明](https://www.lmsys.org/blog/2025-09-22-sglang-deterministic/)

建議設兩層門檻。

- **宣稱精確等價的路徑**應要求逐 token ID 100% 匹配，並先證明參考路徑在相同 GPU、批形、長度和 graph 設定下能自我重現。已有可用起點，PRO 上 `--enable-deterministic-inference` 加 `AX_QSA_STABLE_TOPK=1` 已通過 GPU 檢查，C1 的 24 個 16-token AR 輸出在兩次啟動內及跨啟動均相同。相同設定的 DFlash2 即使關閉 scheduler overlap，啟動內仍只有 11/24 匹配。這個 AR 參考可用於短序列診斷，尚未涵蓋 5090 或 128-token 服務配置。[GPU 實測矩陣](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_short_context/REPORT.md:15)
- **效能路徑**應保存同一行程重播、stock↔stock 跨啟動、AX↔stock 三組分布。報首 token、共同前綴長度、首個分歧位置；在第一個分歧前固定前綴，對照下一 token、top-k 排名及 margin。對宣稱等價的局部改動，直接在同一次 forward 比對 QSA 索引、padding 或提交後的 GDN state。另用有答案的任務檢查品質。改變樹形後的 31/144 完整匹配本身無法判定答案品質或 verifier 是否正確。[既有 receipt 比較器](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/compare_qwen4_runs.py:67) · [同 forward 索引驗證](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_short_context/REPORT.md:114)

## C．哪些效能結論可以保留

**寬度 4 可以保留。** 相同 buckets 下，PRO C8 兩次的增益約為 **26.8%／25.0%**，5090 C4 約為 **24.6%／9.0%**。方向在兩張卡、兩次啟動都一致。這支持已測高併發的預設；低併發仍無足夠證據區分。寬度對照各組都開了短 QSA，因此改為預設關閉後，最便宜的確認是只重測 5090 C4 與 PRO C8。四個 buckets 另有獨立的啟動成功依據，應保留。[寬度與 buckets 配對](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:125)

**節點表限於已測效能配置。** 5090 C2 在兩組都沿用 32 節點，144/144 完全匹配，接近零的時間差可作為負對照。C4 的 code 平均延遲下降 3.6%／5.4%，math 為 0.1%／2.6%，chat 為 2.7%／2.6%，其中 chat 是 0/48 完整匹配。PRO C4 code 的直接 32→16 比較為 528.2→461.6 ms，下降 12.6%。這些數字支持在已測配置採用該表；要量出樹形本身省下多少時間，還需固定前綴與批形，分開報每輪毫秒數、提交 token 數和每請求輪數。[節點表逐工作負載對照](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:165)

**最低成本的決策協定**是把資源花在有爭議的 GPU／併發組合。以固定 prompts 的**每請求端到端延遲算術平均**為主指標，每對新啟動各算一個效果值；穩態 tok/s、p95 TTFT 和接受長度列為輔助指標。同 GPU 交錯 A/B、B/A，配平併發順序。現有兩對只夠篩選，先補至 **4 對獨立啟動**；對節點表這種 1–5% 差異，可預先排定 6–8 對及最小值得採用的改善幅度，按啟動配對估計區間。區間仍跨過門檻就保留不確定結論。24 個請求共享同一次啟動，不能當成 24 次獨立重啟。[計時實作](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/compare_qwen4_runs.py:28)

C8 的八個 warmup 只填滿一波。建議每個併發先跑數個完整波次，確認首次編譯已結束、連續波次的平均延遲穩定，再開始計時。單獨標出停止補入新請求後的排空時間。每次只有 24 個樣本時，p95 是第二慢的請求，適合發現尾延遲異常，精估 p95 則要增加已暖機請求數。[本輪協定](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:23) · [既有排空效應](/Volumes/Ext16TR0/code/ax-engine-sglang/results/b200_gdn_prefill_break/REPORT.md:104)

## D．短 QSA 應由使用者明確開啟

`run_qwen4_5090.sh` 第 73 行同時涵蓋 **`ax` 和 `ax-defaults`**。兩個 route 在變數未設時都會設成 `1`。因此裸跑 `ax-defaults` 不能重現報告的 default-only 組，報告的重現指令靠顯式 `=0` 才能得到那一組。另在四槽 5090，`ax` 還會明設 `--min-free-slots-delay 1`，所以短 QSA 的乾淨比較應採同一個 `ax-defaults` route，只改一個 env。[launcher](/Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/run_qwen4_5090.sh:64) · [重現指令](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:218)

建議兩個 AX route 都尊重外部明設的 `AX_QSA_SHORT_CONTEXT=1`，移除 `${AX_QSA_SHORT_CONTEXT:-1}` 的隱式開啟。PRO C4 相對 stock 的 tok/s 與 p95 TTFT 兩次都較差；但同版 AX 直接 on/off 的平均請求延遲是 **949.1 對 790.2 ms、898.8 對 909.8 ms**，效果反號。實作又依含 lookahead 的實體 `row_width` 決定是否回退，啟用訊息只證明 wrapper 安裝。現有資料足以取消預設，尚不足以制定按 GPU 或客戶端併發切換的規則。下次 A/B 應記錄實體列寬及 prefill／verify 的實際命中數。[PRO C4 實測](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_qwen4_launch_defaults/REPORT.md:62) · [執行時條件](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/qsa_short_context.py:19)

## E．剩餘工作的優先順序

1. **先定位 Qwen4 deterministic DFlash2 的第一個分歧。** 已有可重現的 GPU AR 參考。固定第一個分歧前的 token、position 與批形，比較 target 單步 decode 和 block verify 的同一位置，依序找出最早不同的 QSA 索引、MoE 路由或 logits。這一步能為後續所有寬度與驗證器改動提供可用的正確性門檻。[已知穩定與失敗的配置](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_short_context/REPORT.md:28)
2. **在 27B replay 路徑試 GDN commit 與下一輪 draft 重疊。** C8／C16 的 commit GPU span 是 1.73／2.82 ms，draft 是 4.07／4.34 ms。6–9% 是完全隱藏 commit 的估計上限；目前相近的 vLLM 實測收益為 C8 的 1.29%。先用 trace 證明真正重疊，並在下次 verify、取消或槽位重用前等待正確事件。驗收包括 state、提交 token 與配對後的平均請求延遲。[fold 呼叫](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py:71) · [GPU 時序](/Volumes/Ext16TR0/code/ax-engine-sglang/results/rtx_pro_6000_hotpath_validation/REPORT.md:88) · [vLLM 對照](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/decisions/2026-11-21-dflash-hotpath.md:384)
3. **重新量目前預設路徑的 target verify。** 舊 27B replay trace 在 C8 的 verify 達 20.98 ms，C16 剩餘 verify kernel 時間約 65% 花在 GEMM。先用現行 16／32 節點和實際 padding 形狀，按工作負載量 `verify ms / committed token`，再決定值得動哪個 kernel。前述每請求平均與啟動配對應先接到這兩項實驗，才能辨識小幅收益。[既有 verify 歸因](/Volumes/Ext16TR0/code/ax-engine-sglang/results/rtx_pro_6000_hotpath_validation/REPORT.md:88)

本次為唯讀審查。五項針對性的 CPU 測試通過，另以 `plan()` 驗證節點表的兩個範圍問題。GPU 結論來自既有封存、日誌與報告，本輪未重新啟動 GPU 服務。
