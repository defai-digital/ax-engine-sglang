1. **CONFIRMED｜H200 的 Flash‑Next NVFP4 卡在載入。** PLE 已放在主機記憶體，Marlin 重排專家權重時仍已配置 138.0 GiB，再申請 800 MiB 即 OOM；更換 allocator 設定後重現。優先試分批重排、逐批釋放原權重。驗收是同一張 H200 能冷啟動、保留八個 KV 槽並完成 C1/C8 MTP 測試，同時記錄峰值顯存與 tok/s。這項收益是讓整條服務路徑可用。[H200 載入紀錄](/Volumes/Ext16TR0/code/ax-engine-sglang/results/cross_engine_2026-11-25/REPORT.md:298)

2. **CONFIRMED｜Qwen4 在 RTX PRO 6000 的 C8 驗證寬度過大。** 同用 Marlin、即時准入及 prefill graphs，寬度 8／6／4 分別達 825／891／1,001 tok/s；原生 SGLang 寬度 4 也達 982。寬度 4 目前仍須明設准入。下一步在長短混合提示上交叉測寬度 4/8 與准入門檻 1/2。以兩種啟動順序的 tok/s、p95 TTFT、每輪耗時及接受量，判斷哪些負載值得採用寬度 4。[寬度實測](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_dflash2_followup/REPORT.md:215) · [啟動條件](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:731)

3. **CONFIRMED｜27B 的主要 GPU 成本仍是 target verify。** RTX PRO 6000 replay 在 C8 的 verify／draft 分別為 20.98／4.07 ms；C16 有 65% 的 verify 核心時間用於 GEMM。H200 的約 80%、其中 Marlin MLP 44–50%，來自舊 Marlin 路徑；目前 H200 與 B200 預設樹在同機 C1 三類負載均領先 vLLM。先對現行 Humming、cuTe DSL 和 FP8 投影按實際補齊列數重做 trace。驗收看固定輸入的 verify ms，以及接受量相當時每請求延遲是否下降。[RTX trace](/Volumes/Ext16TR0/code/ax-engine-sglang/results/rtx_pro_6000_hotpath_validation/REPORT.md:88) · [H200](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md:879) · [B200](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md:45)

4. **CONFIRMED｜SM120 樹大小與 Flash‑Next MTP 深度都值得按負載選擇。** RTX PRO 6000 的 C4 程式碼平均延遲，32→16 節點由 528 降至 462 ms，C2 數學卻由 465 升至 511 ms。B200 同為 C8，MTP7 勝在程式碼，MTP3 勝在聊天。用混合流量分別測現有樹節點表 `2:32,4:16`，以及 MTP 原生 `--speculative-adaptive` 對固定 3/7；按實際批量記錄每毫秒提交 token、整體吞吐與各類 p95。[樹延遲](/Volumes/Ext16TR0/code/ax-engine-sglang/results/sm120_batched_trees/REPORT.md:60) · [MTP 實測](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md:1224)

5. **SUSPECTED｜批次樹每輪讀回 GPU 前綴長度，可能阻塞 verify。** `_verify_batched` 在建置樹後同步複製到 CPU，再排 FlashInfer mask；排程器的長度副本可能落後一輪。用 Nsight 量這次等待，再測提前傳送已確認長度的方案。只有 GPU 空檔和端到端 p95 同降，且取消、槽位重用後 mask 仍逐項相符，才算收益。鏈式 replay 的 draft KV append 在 C8 僅 0.35 ms。[讀回位置](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/fc1_branch64.py:39) · [GPU 時序](/Volumes/Ext16TR0/code/ax-engine-sglang/results/rtx_pro_6000_hotpath_validation/REPORT.md:90)

6. **SUSPECTED｜GDN commit 可與下一輪 drafting 重疊。** RTX C8 commit 佔 1.73 ms；AX 目前直接呼叫 fold，1.29% 是 vLLM 的實績。試獨立 stream 與 graph pool，在下次 target verify 前等待事件，取消或回收槽位前排空。驗收看暖機 C8/C16 吞吐、p95 與狀態逐位一致。[commit](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py:71) · [重疊實驗紀錄](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/decisions/2026-11-21-dflash-hotpath.md:384)

7. **CONFIRMED｜Qwen4 的未解分歧已縮小到可對照的範圍。** SM120 上，AX 穩定選擇器配合 deterministic 設定，AR 跨重啟重現 24/24；同設定的 DFlash2 即使關閉排程重疊，啟動內也只重現 11/24。固定首個分歧前綴、輸出長度與批形，逐層比較 QSA 索引、MoE 路由與 logits。成功標準是定位第一個不一致算子，並在修正後重跑完整 token ID 對照。[重現矩陣](/Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_short_context/REPORT.md:28)

8. **CONFIRMED｜短 sweep 會把尾端排空與冷編譯算進收益。** B200 C8 最後一個程式碼請求獨跑 28–35 或 55–60 輪，足以讓同一路徑從約 3,100–3,400 掉到 2,700 tok/s。另有新形狀首次編譯拖慢首輪。分開量冷啟動與暖機，持續補滿八個請求，另報排空時間；以跨啟動配對的每請求延遲及穩態 tok/s 確認排名。[尾端分解](/Volumes/Ext16TR0/code/ax-engine-sglang/results/b200_gdn_prefill_break/REPORT.md:104) · [首次編譯](/Volumes/Ext16TR0/code/ax-engine-sglang/results/b200_prefill_graph/REPORT.md:51)

**已核對，已完成或可結案**

- 批次樹節點表已按 CUDA graph 批量選擇，Thor 合格配置已有預設。`AX_CHAIN_WIDTH_BY_BATCH` 屬 DFlash 樹工作器；MTP 已有按批量調節的原生機制。[樹策略](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/policy.py:30) · [Thor 預設](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py:535) · [MTP 策略](/Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_adaptive_live.py:4)
- FA2 固定 offsets 重用與 KV graph／直接寫入均已實測。縮小 draft 詞表節省不到每輪 1%，暖機吞吐未穩定改善；FP8 tactics 在 RTX PRO 6000 雖快約 2%，兩種順序均僅 57/64 輸出相符，宜保留選用。[FA2](/Volumes/Ext16TR0/code/ax-engine-sglang/results/rtx_pro_6000_plan_reuse/REPORT.md:4) · [詞表](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md:1055) · [FP8](/Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md:475)
