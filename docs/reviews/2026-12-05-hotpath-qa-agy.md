以下依預期端到端收益排序列出剩餘熱點、瓶頸與不穩定項目（均為唯讀檢視結果）：

1. **SM120 批次樹節點數未依批次切換** — **CONFIRMED**
   - **位置**：[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L535-L579)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L939-L942)、[docs/performance.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md#L629-L640)
   - **問題與原因**：`AX_BTREE_NODES_BY_BATCH` 已實作，但 `_plan_btree_nodes` 僅在 SM110（`TREE_ATTENTION_SM110`）啟用。SM120 預設全程跑 32 節點，但 RTX PRO 6000 實測 16 節點在 C4 快 +37.1%/+16.4%/+9.8%、C8 快 +9.0%/+4.3%/+0.3%（code/math/chat mean request time）。
   - **下一步實驗**：於 SM120 預設啟用 `AX_BTREE_NODES_BY_BATCH="2:32,4:16"`（或 `adaptive`），進行 C1/C2/C4/C8 雙向啟動對照。
   - **驗證指標**：C4/C8 mean request time 改善 ≥10% / ≥4%，C1/C2 無退步。

2. **Qwen4 SM120 基礎 AR 執行期不可重現與確定性模式失敗** — **CONFIRMED**
   - **位置**：[results/qwen4_dflash2_followup/REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_dflash2_followup/REPORT.md#L18-L112)
   - **問題與原因**：SM120 單請求 AR 即使關閉 CUDA graph、切換 CUTLASS MoE 或 `--bf16-gemm-backend torch`，同次啟動 16-token 序列僅 3/24–10/24 完全一致，decode 與 fresh prefill 的 top-2 logits 發生翻轉；`--enable-deterministic-inference` 因 FlashInfer QSA top-k 512 不支援圖捕捉而啟動失敗。無穩定基線將無法歸因後續調優。
   - **下一步實驗**：逐層比對 decode 與 prefill 張量以定位非確定性核函數，並於 GPU 驗證 `AX_QSA_STABLE_TOPK=1` 搭配 decode graph 的穩定性。
   - **驗證指標**：24/24 C1 16-token 序列跨啟動完全一致，且確定性模式可完成圖捕捉。

3. **Batched-Tree / DFlash2 Host 規劃同步與 Draft KV 最佳化未預設啟用** — **CONFIRMED**
   - **位置**：[fc1_branch64.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L41-L42)、[ax_btree.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_btree.py#L24-L115)、[ax_dflash_plan.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_dflash_plan.py#L15-L106)、[ax_dflash_kv_direct.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py#L83-L124)
   - **問題與原因**：(a) `_verify_batched` 每輪執行 `prefix.detach().to('cpu', torch.int64)` 同步 D2H 拷貝，且 `beam_tree_batched` 與 `tree_arrays` 每輪以 Python 迴圈及多組小 matmul Eager 執行；(b) `AX_DFLASH_PLAN_REUSE` 與 `AX_DFLASH_KV_DIRECT` 在 `defaults.py` 預設關閉，且僅 patch `DFlashWorkerV2`，未覆蓋 `worker_gen.py` 產生的 `DFlashTreeWorkerV2`。
   - **下一步實驗**：補齊 `DFlashTreeWorkerV2` hook 後在 replay 預設測試 `AX_DFLASH_PLAN_REUSE=1` + `AX_DFLASH_KV_DIRECT=1`；將 `ax_btree` 樹建構包入單一 CUDA graph/Triton kernel 並消除同步 `prefix.to('cpu')`。
   - **驗證指標**：Nsight `verify_prepare` / `draft_kv_append` 與 GPU 空隙縮短，C8/C16 mean request time 顯著下降。

4. **FP8 Verify Tactic 未納入預設啟動** — **CONFIRMED**
   - **位置**：[docs/performance.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md#L475-L492)、[docs/decisions/2026-11-21-dflash-hotpath.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/decisions/2026-11-21-dflash-hotpath.md#L391-L405)
   - **問題與原因**：RTX PRO 6000 C8 實測 64-row GDN QKVZ FP8 tactic 減少 4.55% 投影時間、端到端提升 +1.95% 至 +2.61%，但僅有離線 probe，尚未依 `(GPU, shape, 精度)` 整合進 `defaults.py`。
   - **下一步實驗**：將通過位元一致驗證的 SM120 48/64-row tactic 表加入 `defaults.py` 並跑雙向 C8 對照。
   - **驗證指標**：雙向 C8 throughput 穩定提升 >2%，且單請求輸出位元一致。

5. **MTP 路徑缺少依批次切換寬度與 Qwen4 Width-4 自動排程** — **CONFIRMED**
   - **位置**：[ax_chain.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_chain.py#L14)、[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L727-L740)、[results/qwen4_dflash2_followup/REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/qwen4_dflash2_followup/REPORT.md#L217-L220)
   - **問題與原因**：`AX_CHAIN_WIDTH_BY_BATCH` 僅適用於 DFlash2（`ax_chain.py`），EAGLE/MTP（Qwen3.8-Flash-Next）無法依併發切換 MTP3/MTP7。此外 `defaults.py:736` 對 Qwen4 DFlash2 的 `--min-free-slots-delay 1` 僅限 width 8，未覆蓋實測更快的 width 4（Marlin C8 達 1,001.4 tok/s）。
   - **下一步實驗**：於 EAGLE/MTP worker 實作依 `batch_size` 切換投機步數（如 C1–4 用 MTP7、C5+ 用 MTP3）並跑混合併發對照。
   - **驗證指標**：混合併發 mean request time 優於固定 MTP3/MTP7，且無圖切換停頓。

6. **GDN 接受前綴 Commit 與 Drafting 未重疊執行** — **CONFIRMED**
   - **位置**：[ax_gdn_chain_replay.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_gdn_chain_replay.py#L44-L84)、[docs/decisions/2026-11-21-dflash-hotpath.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/decisions/2026-11-21-dflash-hotpath.md#L384-L389)
   - **問題與原因**：`_replay_commit` 於主串流同步執行 `commit_gdn_replayssm_fold_after_verify`，未與下一輪 drafting 重疊（vLLM 透過第二串流重疊在 C8 獲 +1.29% 增益）。
   - **下一步實驗**：以獨立 commit stream + event sync（下一輪 target verify 前等待）隔離 draft 緩衝區並跑 C8/C16 對照。
   - **驗證指標**：Nsight 顯示 commit 與 draft forward 重疊，C8 tok/s 提升 >1%。

7. **基準量測高變異（C8 尾端請求效應與首輪編譯）** — **CONFIRMED**
   - **位置**：[docs/performance.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md#L156-L158)、[docs/performance.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md#L560-L562)
   - **問題與原因**：C8 tok/s 受最後完成請求的 verify 輪數支配（B200 讀數可在 2,700 與 3,100–3,400 間跳動）；首輪 `cute-dsl` 與 prefill graph 編譯使首輪 C8 TTFT 達 3.85 s。
   - **下一步實驗**：以 mean request time / p95 TPOT 為主指標，並在計時前強制執行覆蓋所有 `cuda_graph_bs` 的暖機。
   - **驗證指標**：跨 pass 與跨伺服器變異降至 <2%。

---

### 已檢查、已完成或已關閉項目 (Checked, already done or closed)
- **B200/H200 27B NVFP4 單請求落後 vLLM**：H200 已透過 `AX_NVFP4_HUMMING=1`（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L306-L353)）取代 Marlin 並在 prefill graph 下反超 vLLM（+4–21%）；B200 透過 `AX_GDN_PREFILL_POOL/GRAPH` 與 `AX_GDN_VERIFY_*` 亦已追平/領先。
- **SM100 GDN prefill graph 與一發 Q/K/V prepare**：已實作並預設開啟（[defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L677-L708)）。
- **`AX_BTREE_NODES_BY_BATCH` 功能本身**：已於 `policy.py` / `ax_chain.py` 實作完成，僅缺 SM120 預設啟用。
- **`AX_DFLASH_DRAFT_VOCAB`（縮減 draft 詞表）**：已實測結案；節省 <1%（46–90 µs），因接受率微降與回退開銷導致端到端無增益（-2.47% 至 +0.26%，[docs/performance.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/docs/performance.md#L1046-L1108)）。
