**結論：四項現在都不值得投資。** 外掛是純 Python 套件（`pyproject.toml:13,31`），核心與排程依決策留在後端，兩專案不互引 runtime（`docs/decisions/2026-11-17-maintenance-boundaries.md:5-8,35`）。

**逐項**
- **Rust 主機端：不值得。** 已量測：每輪放回一次 GPU 同步，收益由 1.123 降至 1.014；未同步時主機 3.32 ms 藏在 6.85 ms 的回合之後（`results/track_l_l0/REPORT.md:115-124,185-198`）。主機成本是等待與結構，不是算術。capture 與其前的同步只在初始化執行（`ax_btree.py:220-224`），重播時不執行這些 Python。
- **CPU 組合語言：不值得。** 熱路徑沒有主機算術，只有小 numpy 表（`ax_gdn_prefill_graph.py:72-88`）、CPU 張量 max/sum（`ax_btree.py:181-182`），以及僅 adaptive 路徑每輪約 0.4 ms 的小張量啟動（`ax_chain.py:217`）。成本是呼叫分派。
- **Inline PTX：只當例外。** 全樹僅 `ax_norm_fp4.py:32-49` 兩處，移植自 vLLM。已量測（3 台伺服器）：單客戶 +2~5%，八客戶 code −10.7%（受單一請求混淆），18/24 貪婪輸出改變，因此維持 opt-in（`results/b200_gdn_prefill_break/REPORT.md:76,85,112-117`）。收益來自融合。
- **手寫 SASS：不值得。** Thor 一輪 GEMM 約 76 ms，樹核心、快照與其餘約 6 ms（`results/thor_batched_trees/REPORT.md:309-315`）。MoE tactic 搜尋最好 0.4–0.6%（`results/minimax_thor_speed/REPORT.md:426-451`）；fold 的 8/16/32 欄 tile 皆約 0.179/1.660 ms（`results/rtx_pro_6000_plan_reuse/REPORT.md:84-99`）。MiniMax 報告中，位元組減半的 W8A16 得 +17~26%，bitwise 相等的 Q/K 融合只有 +0.3/+1.6%，在開機變異內（`:91-96,646-650`）。
- **診斷與選用路徑**：`AX_DBG`、`AX_CHECK`、`AX_FORCE_SYNC` 與 round dump 的 `.cpu()`／`.tolist()` 都不在預設路徑（`fc1_fused.py:151-159,289-316`、`ax_fast.py:103-115`、`ax_chain.py:972-1010`）。

**支持投資的最強論據**：RTX PRO 6000 八客戶 AX 落後 vLLM 19.8%（584.3 對 700.3 tok/s），而 plan reuse、KV graph、direct KV、FP8 draft KV、fold tile 五項微調皆 ≤1% 或為負。但 vLLM 把 GDN decode 換成 Triton 只慢 0.57%、仍領先 19.2%（`results/rtx_pro_6000_plan_reuse/REPORT.md:40-74`），差距不在手寫 GDN 核心，且尚未歸因。

**優先位置**
1. `ax_gdn_prefill_graph.py:142`：SM100 預設開啟（`defaults.py:780`），卻仍呼叫 SGLang 1.0.0 已移除的 `mamba2_layer_cache`，v1.0.0 的 B200 量測因此失敗後關閉（`results/b200_sglang_v1_speed/REPORT.md:10-14`）。0.5.23 上每個 prefill step 的主機時間 23 → 2.8 ms。這是純 Python 工作，也是最大的主機端槓桿；能否移植未查證。
2. `fc1_branch64.py:42`：批次樹每輪仍有一次阻斷 readback，正是 `ax_fast.py` 為單一請求移除的那類成本（未量測）。

**能改變判斷的實驗**
- 在 SGLang 1.0.0 的預設啟動上，對 RTX PRO 6000 八客戶 lane 做 per-kernel exclusive 追蹤（如 B200 的 `trace_tok.py`）。落在頻寬 bound 的 fold／GEMM 就改位元組；落在主機空隙就做擷取與去同步；只有落在 compute-bound 的自有核心，PTX 才成立。
- 延遲探針：在 `ax_chain.begin_round`（`ax_chain.py:305`）插入 2 ms 主機忙碌等待。吞吐不變，代表主機有餘裕，Rust 無益。
- 核心改動先做 standalone CUDA graph A/B，每臂多台伺服器：MiniMax 的 13% 表面增益在重複後消失。

**正確性檢查**：bitwise（狀態、conv 視窗、遮罩，如 `AX_CHECK=1`）、24 提示貪婪輸出、每 token 的 fp32 prefix audit（`benchmarks/sglang/prefix_audit.py`）。commit corpus 只是 host oracle，不取代取樣驗證器。非 bitwise 者（norm_fp4、W8A16）需 teacher-forced 檢查。

**不可外推**：多數數字量自 SGLang 0.5.22／0.5.23 與 AX 0.6.3–0.7.0；v1.0.0 的 B200 關閉了 prefill graph。Thor 的 99.6% 使用率、MiniMax 的 99.5 ms 等待與 375/726 ms 加總都不是可加速比例。行號取自工作樹，未能以 git 比對基準；未執行測試或推論。
