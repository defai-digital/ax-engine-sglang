以下針對 Jetson Thor 雙機 PP2/TP1 環境上執行 MiniMax-M2.7 NVFP4 的效能瓶頸、TP1 QK-RMSNorm 融合方案與驗證標準進行唯讀審查。

---

### 1. 速度假設優先順序（區分上游旗標與 AX 產品修改）

根據 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md) 與 [bench_minimax_thor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py)，目前 Stock SGLang 1.0.0（約 6.44–6.53 tok/s @ C1、33.75–33.92 tok/s @ C4）與 vLLM 0.34.0（16.74 tok/s @ C1、38.04 tok/s @ C4）在 **eager 模式** 下存在 2.60× 的單請求差距。依影響潛力排序如下：

1. **優先序 1：啟用 SGLang Decode CUDA Graph Replay（上游旗標，非 AX 產品修改）**
   - **證據**：在 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md#L58-L63) 中，Stock 與 AX 皆關閉 CUDA Graph（eager decode）。Stock 從 C1（6.44 tok/s）到 C4（33.92 tok/s）吞吐量放大了 **5.27×**（超過並發倍數 4×），強烈顯示 C1 並非受限於記憶體頻寬或算力，而是嚴重受制於 Python 排程、PP2 迴圈與逐層小批次 kernel launch（包含 [minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L461-L474) 每層呼叫的 `.contiguous()`、`rms_sumsq_serial` 與 `rms_apply_serial`）的 CPU/launch 延遲。
   - **可證偽測試**：維持相同 M2.7 NVFP4 checkpoint、PP2/TP1、BF16 KV cache 與 [bench_minimax_thor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py)（`C1, C4, C4, C1`、seed 42、64 tokens），僅移除 `--disable-cuda-graph` 在 Stock SGLang 1.0.0 上重測。
   - **證偽條件**：若 C1 吞吐量未顯著逼近或超越 vLLM 的 16.74 tok/s（例如仍低於 12 tok/s），或在 PP2 下 CUDA Graph 擷取/重放失敗，則代表主要瓶頸不在 eager launch 開銷（或 PP2 CUDA Graph 存在相容性阻礙）。

2. **優先序 2：切換 NVFP4 MoE / FP4 GEMM 後端至 Marlin（上游旗標／後端選擇；若上游未接線才屬 AX 產品修改）**
   - **證據**：[REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md#L60-L68) 顯示 vLLM 0.34.0 同樣在 **eager 模式** 下，憑藉 **weight-only Marlin NVFP4 MoE**（搭配 FlashInfer attention autotuning）即達成 16.74 tok/s @ C1 與 38.04 tok/s @ C4；反觀 Stock SGLang 使用 FlashInfer CUTLASS FP4 與 MoE kernels。在 Thor 120 W 的小批次解碼（M=1 或 M=4）情境下，weight-only Marlin 的反量化融合常比需要動態量化啟動與較重 epilogue 的 CUTLASS FP4 MoE 更具優勢。
   - **可證偽測試**：維持 eager 模式（關閉 CUDA Graph，以對齊 vLLM 的條件），將 SGLang 的 FP4 / MoE 執行後端切換為 Marlin（確認 SGLang 1.0.0 對應旗標是否支援 `minimax_m2` NVFP4），執行同一組 `bench_minimax_thor.py` 測試。
   - **證偽條件**：若 SGLang 在 eager + Marlin 下仍無法大幅縮短與 vLLM 在 C1（16.74）及 C4（38.04）的差距，或 SGLang 1.0.0 尚未支援 MiniMax NVFP4 的 Marlin MoE 路徑，則表示差距來自排程/注意力實作，或需要 AX/上游補齊 Marlin 接線。

3. **優先序 3：啟用 Native PP 通訊重疊選項（上游環境變數／旗標）；另列 AX TP1 QK-RMSNorm 融合（AX 產品修改）**
   - **證據**：在 [scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L663-L706) 中，SGLang 1.0.0 內建 `SGLANG_PP_COMM_OVERLAP`（預設 `False`，見 [environ.py](file:///tmp/ax-minimax-win-20261210/source/environ.py#L789)）將 PP P2P 收發移至獨立 `pp_comm_stream`，並可透過 `pp_async_batch_depth > 0` 將微批次環擴大為 `pp_size + pp_async_batch_depth`（`exchange_outputs_before_forward = True`），在 10GbE `mgbe0_0` NCCL socket 上重疊 GPU 計算與 CPU/通訊延遲。
   - **可證偽測試**：在已驗證的 CUDA Graph / MoE 設定上，開啟 `SGLANG_PP_COMM_OVERLAP=1`（並視情況測試 `pp_async_batch_depth=1`）重跑 `bench_minimax_thor.py`。
   - **證偽條件**：C1 因僅單一請求無法跨微批次重疊，預期主要觀察 C4 吞吐與 TTFT；若 C4 吞吐未提升或出現穩定性/同步退化，則 PP 通訊並非當前 64-token 測試的主要瓶頸。
   - **關於 AX TP1 QK-RMSNorm 融合（AX 產品修改）**：在 [minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L408-L423) 中，`MiniMaxM2QKRMSNorm` 僅在 `self._world_size > 1` 時走 `_forward_fused`，TP1 固定走 `_forward_naive`（[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L461-L474)）：先執行兩次 `q.contiguous(), k.contiguous()`（因 `qkv.split(...)` 產生非連續 strided view），再依序啟動 `rms_sumsq_serial` 與 `rms_apply_serial`。將其融合為單一 Triton kernel 可省去每層 2 次記憶體拷貝與 1 次 kernel 啟動，但預期收益屬於微幅最佳化，應在確認 CUDA Graph 與 Marlin 效果後再進行配對 A/B 驗證（或作為互補）。

---

### 2. 融合正確性風險、支援形狀邊界與 PP 不變量（測試覆蓋清單）

#### A. TP1 QK-RMSNorm 融合正確性風險
1. **Strided 輸入讀取與全新連續輸出**：[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L755-L758) 中 `q, k, v = qkv.split(...)` 的 `q` 與 `k` 具有非連續的 `stride(0) = q_size + 2 * kv_size`、`stride(1) == 1`。融合 kernel 必須依 `stride_x1`、`stride_x2` 讀取，**不可假設輸入連續**，且必須防護 `x1.stride(-1) == 1 and x2.stride(-1) == 1`；輸出則須配置全新連續的 `out1, out2`，不可原地覆寫 `qkv`（避免影響 `v` 或後續 `rotary_emb`）。
2. **兩組獨立 FP32 歸約與運算順序**：須嚴格維持 [rmsnorm_sumsq_kernel_serial](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L121-L153) 與 [rmsnorm_apply_kernel_serial](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L156-L200) 的數值順序：分別轉 `tl.float32` 計算 `sum_sq1`（除以 `D1`）與 `sum_sq2`（除以 `D2`），再以 `tl.rsqrt(sum_sq / D + eps)` 計算後依 `(x_f32 * inv_rms * w_f32).to(x.dtype)` 寫回。任何混用歸約、改變乘序或中途降精，在深層疊代後都可能翻轉 greedy argmax。
3. **遮罩與越界防護**：非 2 的冪次維度須使用 `offsets < D` 遮罩，讀取 `x` 時 `other=0.0`（避免污染 `sum_sq`），寫回 `out` 時帶 `mask`。
4. **TP > 1 與非 CUDA 嚴格閘控**：僅限 `attn_tp_size == 1`（`_world_size == 1`）、`is_cuda` 且型別一致時啟用；`attn_tp_size > 1` 必須退回原本含 `attn_tp_all_reduce` 的路徑，CPU/AMX 退回 `_forward_cpu` 或 `_forward_naive`。

#### B. 支援形狀邊界（Shape Boundaries）
- **Token 數 `B`**：須覆蓋 `B == 0`（不應觸發無效 Triton grid launch）、`B == 1`（C1 decode）、`B == 4`（C4 decode）至 `B == 512`（chunked prefill）與 `B == 4096`（max batch/context）。
- **特徵維度 `D1`（`q_size`）與 `D2`（`kv_size`）與暫存器壓力**：現有 `_forward_naive` 分成兩個 kernel，單一 kernel 僅需同時持有部分張量；若單一融合 kernel 同時將 `x1, w1, x2, w2` 載入暫存器，當 `D1` 較大（例如非 2 的冪次如 6144 導致 `BLOCK_SIZE1 = 8192`）且 `D1 != D2`（GQA）時，在 Thor 上可能發生暫存器溢出（register spill）或編譯/啟動失敗。建議在單一 CTA 內循序處理 `x1/w1` 與 `x2/w2` 以重用暫存器，或設定 `max(BLOCK_SIZE1, BLOCK_SIZE2)` 上限並在超限時安全退回 `_forward_naive`。
- **資料型別**：覆蓋 `bfloat16`、`float16`、`float32`。

#### C. PP 不變量與 AX 攔截測試（參考 [plugin.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/plugin.py)、[compat.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/compat.py)、[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py)）
1. **啟動與可逆掛鉤**：透過 [compat.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/compat.py#L46-L75) 的 `installation()` / `patch_attribute` 註冊，確保啟動失敗時可完整回滾；PP2 各 rank 透過環境變數繼承保持一致的啟用狀態（參見 [defaults.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L3-L5)）。
2. **PP 通訊重疊同步**：啟用 `SGLANG_PP_COMM_OVERLAP=1` 時，須驗證 `pp_comm_stream` 與 `forward_stream` / `copy_stream` 間的 event fence（`launch_event`、`output_recv_event`、`d2h_event`、`_pp_apply_war_barrier`）無 WAR 資料競爭。
3. **Skip comm 與 Async Batch Depth 一致性**：若啟用 `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM` 或 `pp_async_batch_depth > 0`，須驗證跨 rank 不會因 skip 條件不對稱而死結，且 `_pp_mark_capacity_digest` / `_pp_check_capacity_digest` 與 `mbs`/`mb_metadata` 在各微批次間保持一致。
4. **CUDA Graph + PP2 隔離**：CUDA Graph 僅擷取單 rank 前向計算，不可誤擷取跨 rank P2P 通訊或過時的暫存緩衝區指標。

---

### 3. 足以支持發布（Shipping）的實測證據與仍未驗證的範圍

#### 足以支持發布的證據門檻
1. **同基準配對效能達標**：在相同的雙機 Thor（120 W）、`mgbe0_0` 10GbE、pinned M2.7 NVFP4 checkpoint、BF16 KV cache 與 [bench_minimax_thor.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/benchmarks/sglang/bench_minimax_thor.py) 下：
   - C1 輸出吞吐量 **> 16.74 tok/s** 且 C4 輸出吞吐量 **> 38.04 tok/s**（超越 vLLM 0.34.0）。
   - TTFT 不顯著退化（C1 中位數約 <= 503–560 ms；C4 中位數 <= 839 ms，並盡可能維持長提示詞優於 vLLM 2,066 ms 的表現）。
2. **雙向開機順序的配對 GPU A/B 測試**（針對任何 AX 產品修改）：鑑於 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_nvfp4/REPORT.md#L147-L163) 顯示反轉開機順序曾使 C4 差距從 -7.9% 縮減至 -0.7%，AX 修改（如 TP1 QK-RMSNorm 融合）必須在 **開啟（AX）與關閉（Baseline）兩種開機順序** 下各跑完暖機後的 `C1, C4, C4, C1`，證明增益穩定超過執行噪音；若僅靠上游旗標即可達標，則應優先採用上游組態而非維持客製 kernel patch。
3. **數值與品質驗證**：
   - **張量級數值比對**：TP1 QK-RMSNorm 融合輸出與 `_forward_naive` 在 `B in {0, 1, 4, 16, 512}`、strided `qkv.split` 輸入與 BF16/FP16 下誤差在 1 ULP 內（`allclose` 通過）。
   - **CPU/單元測試**：`python -m unittest discover -s ax-engine-sglang/tests` 全數通過（含形狀邊界、TP>1 與非 CUDA 退回）。
   - **端到端生成品質**：C1 維持與 Stock SGLang 16/16 的 greedy-prefix digest 一致（8/8 自我重複一致）；因 C4 在 Stock 本身即不具完全決定性（僅 2/8–3/8 自我一致），C4 須額外補充 **不限 64 tokens 的完整生成與標準品質基準評測**（如長輸出連貫性、程式碼/數學正確率）確認無退化。

#### 仍未驗證（Unproven）的範圍
- **長上下文與高並發**：目前基準僅涵蓋 19–426 輸入 tokens、64 輸出 tokens、C1/C4 與 4 個請求槽位；32K+ 長上下文、開啟 prefix caching（radix cache）或 C16+ 高並發表現仍未驗證。
- **隨機採樣（`temperature > 0`）與長輸出穩定性**：基準強制 `temperature=0`、`ignore_eos=True` 與 64 tokens 截斷，取樣路徑與 EOS 行為未被覆蓋。
- **其他部署拓撲與量化設定**：FP8 KV cache、TP > 1、或綁定多條 QSFP / RDMA 網路的表現。
- **投機解碼（DFlash）與 MiniMax-H3**：SGLang 1.0.0 PP2 尚不支援 NVIDIA block-8 `DFlashDraftModel`，且 M2.7 文字優化與無法初始化的 H3 diffusion 管線無關。
