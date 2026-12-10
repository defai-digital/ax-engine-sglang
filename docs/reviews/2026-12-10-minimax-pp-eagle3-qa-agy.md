以下為 **MiniMax M2.7 NVFP4 PP2 + 單層 EAGLE3** 設計的唯讀審查結果（未修改任何檔案、未啟動模型或變更主機狀態）。

---

### 整體結論

此實驗方案（TP1/PP2、單層 EAGLE3、`topk=1`、無 attn DP/CP、無 PD 分離、無 adaptive width、沿用原生 `dspark_hidden_states` 線槽與 `PPSpecRelayInput`）在架構上可行，且**不需更動目標驗證邏輯**；但在目前鎖定的 SGLang 1.0.0 原始碼中，**直接執行會立即觸發多個硬性阻斷點（hard blockers）**，主要集中在 PP worker 流程缺少非末級 guard、`MiniMaxM2` 的 aux 擷取僅限末級且未實作 `dspark_hidden_states` proxy 尺寸與傳輸、`BaseRunner` dummy buffer 漏配該槽位，以及 `validation_hook` 封鎖 `EAGLE3`。

---

### 1. PP Worker 與啟動驗證（Hard Blockers）

1. **參數驗證直接拒絕 `EAGLE3`**
   - **位置**：[validation_hook.py](file:///tmp/ax-minimax-win-20261210/source/arg_groups/validation_hook.py#L242-L275)
   - **問題**：`check_pipeline_parallel_compat()` 明確斷言 `cfg.speculative_algorithm.upper() == "EAGLE" and not cfg.enable_multi_layer_eagle`，會直接拒絕 `"EAGLE3"`。
   - **建議修正與測試**：僅針對受控條件（`SGLANG_ENABLE_PP_SPEC=1`、`tp_size == 1`、`pp_size == 2`、`speculative_algorithm == "EAGLE3"`、`not enable_multi_layer_eagle`、`speculative_eagle_topk == 1`、`attn_cp_size == 1`、`disaggregation_mode == "null"`、`not speculative_adaptive`、`not attn_dp_enabled_of(cfg)`）放行，其餘組合維持原斷言。

2. **非末級 PP rank 在 decode/verify 階段會對 `None` 呼叫 `draft_worker`**
   - **位置**：[eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1450-L1460) 與 [eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1589-L1694)
   - **問題**：`EAGLEWorkerV2.__init__` 僅在末級建立 `self._draft_worker`（rank 0 為 `None`）。在 `_forward_prefill_batch`（[L1722-L1723](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1722-L1723)）有 `if self._draft_worker is None: return batch_output`；但 **decode/verify 分支完全缺少此保護**：
     - 若 rank 0 遇到 `batch.spec_info is None`（例如 idle batch），[L1598-L1600](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1598-L1600) 會讀取 `self.draft_worker.draft_runner` 而崩潰。
     - `self.verify(...)`（[L1628](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1628)）之後，[L1648-L1650](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1648-L1650) 直接呼叫 `self.draft_worker._draft_extend_for_decode(...)`，rank 0 必觸發 `AttributeError`。
   - **建議修正與測試**：在 `self.verify(...)`（及 `on_publish`）之後、進入 `_draft_extend_for_decode` 與 tail-draft 之前加入 `if self._draft_worker is None: return batch_output`；並確認 idle batch 在 PP+spec 下已由 `_pp_spec_rebuild_verify_input`（[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L1583-L1590)）先填入 `EagleVerifyInput`，或對 `self._draft_worker is None` 的 idle 路徑做安全退避。

3. **MiniMax `set_eagle3_layers_to_capture` 與 `forward` 在 rank 0 會漏抓或解包崩潰**
   - **位置**：[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L970-L1018) 與 [minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L1070-L1115)
   - **問題**：
     - `set_eagle3_layers_to_capture`（[L1071-L1072](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L1071-L1072)）在非末級直接 `return`，導致 rank 0 的 `self.capture_aux_hidden_states` 維持 `False`、`layers_to_capture` 為空。
     - 若僅移除該 `return`，`MiniMaxM2Model.forward` 在非末級（[L1010-L1011](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L1010-L1011)）仍只回傳 `PPProxyTensors`（單一物件，未打包 `aux_hidden_states`），而 `MiniMaxM2ForCausalLM.forward`（[L1106-L1107](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L1106-L1107)）會對 `self.capture_aux_hidden_states=True` 強制執行 `hidden_states, aux_hidden_states = hidden_states`，導致 `TypeError: cannot unpack non-iterable PPProxyTensors object`。
     - 此外，[L984](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L984) 的 `can_run_tbo` 路徑（`model_forward_stages`）未傳遞 `captured_last_layer_outputs`，須確保 TBO 在此實驗中關閉。
   - **建議修正與測試**：
     - 保留原生編號邏輯（`[2, num_layers // 2, num_layers - 3]` 或 `[val + 1 for val in layer_ids]`），讓所有 PP rank 都執行 `set_eagle3_layers_to_capture`。
     - 仿照 [kimi_k3.py](file:///tmp/ax-minimax-win-20261210/source/models/kimi_k3.py#L3520-L3534) 在 rank 0 回傳 `proxy_tensors` 時將已擷取的 `aux_hidden_states` 串接寫入 `proxy_tensors.tensors["dspark_hidden_states"]`；并在 `MiniMaxM2ForCausalLM.forward` 以 `if self.pp_group.is_last_rank:` 包住 tuple 解包。

---

### 2. Hidden-State Row Order 與特徵順序

1. **Rank 0 / Rank 1 層特徵拼接順序與缺失防呆**
   - **位置**：[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L890-L894)、[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L983-L1018)、[aux_hidden_states.py](file:///tmp/ax-minimax-win-20261210/source/layers/aux_hidden_states.py#L97-L102)
   - **機制與風險**：`MiniMaxM2DecoderLayer.forward` 是在進入第 `i` 層前透過 `attn_boundary.prepare(..., capture_gathered=captured_last_layer_outputs)` 擷取（即第 `i-1` 層輸出）。
     - 若 rank 0 負責 `0..end_layer-1`，所有 `i < self.end_layer` 的目標層會在 rank 0 依序進入 `aux_hidden_states` 並打包為 `[T, K0 * H]` 送往 `dspark_hidden_states`。
     - Rank 1 在進入本地 `for i in range(self.start_layer, self.end_layer)` **之前**（參考 [kimi_k3.py](file:///tmp/ax-minimax-win-20261210/source/models/kimi_k3.py#L3486-L3491)），必須先將 `pp_proxy_tensors["dspark_hidden_states"]` **前置（prepend）**到 `aux_hidden_states`，這樣 `pack_aux_hidden_states()` 才會依原生層序拼出 `[T, (K0 + K1) * H]`。
     - **嚴禁靜默補零**：若 rank 1 預期收到 rank 0 的前綴（`K0 > 0`），且 `not forward_batch.forward_mode.is_idle()` 時 `pp_proxy_tensors` 缺少 `"dspark_hidden_states"`，應直接 `raise RuntimeError` / `assert`，不可偽造全零張量。

2. **跨 stage 的 Token Row 對齊**
   - **位置**：[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L1592-L1603)、[pp_spec_relay.py](file:///tmp/ax-minimax-win-20261210/source/speculative/pp_spec_relay.py#L135-L147)
   - **確認事項**：TP1/PP2 且無 attn CP/DP 時，`_pp_spec_rebuild_verify_input` 會依 `live_rids` 重新對齊 `PPSpecRelayInput`，確保 rank 0 與 rank 1 在 `TARGET_VERIFY` 送入完全相同的 `(bs * 4)` token 列順序。因此在 `pp_proxy_tensors` 中的 `dspark_hidden_states` 列索引與 `hidden_states`/`residual` 嚴格 1:1 對應。

---

### 3. Graph Shape / Lifetime 與 Buffer 配置（Hard Blockers）

1. **`MiniMaxM2ForCausalLM` 未實作 `get_pp_proxy_dspark_hidden_size()`**
   - **位置**：[misc_utils.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/model_runner_components/misc_utils.py#L104-L116)、[model_runner.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/model_runner.py#L905-L912)、[buffers.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner_utils/buffers.py#L99-L102)
   - **問題**：`MiniMaxM2ForCausalLM` 未實作 `_SupportsDSparkPPProxy` 協定（`get_pp_proxy_dspark_hidden_size() -> int`），導致 `resolve_pp_proxy_dspark_hidden_size()` 一律回傳 `0`。
   - **後果**：
     - [DecodeCudaGraphRunner](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py#L579-L581) 與 [PrefillCudaGraphRunner](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/prefill_cuda_graph_runner.py#L511-L513) 都不會配置 `buffers.pp_proxy_tensors["dspark_hidden_states"]`。
     - 在 decode graph replay 時，[DecodeCudaGraphRunner](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py#L1644-L1647) 執行 `buf = self.buffers.pp_proxy_tensors.get(k); if buf is not None: buf[:v.shape[0]].copy_(v)` 會因 `buf is None` 而**靜默丟棄** rank 0 傳來的 `dspark_hidden_states`！
   - **建議修正**：在 `MiniMaxM2ForCausalLM` 實作 `get_pp_proxy_dspark_hidden_size()`（比照 [kimi_k3.py](file:///tmp/ax-minimax-win-20261210/source/models/kimi_k3.py#L3676-L3680)，回傳 `self.config.hidden_size * sum(layer < self.model.start_layer for layer in (self.model.layers_to_capture or []))`；注意 MiniMax 的 `layers_to_capture` 是直接比對 `i in self.layers_to_capture`，故條件為 `layer < self.model.start_layer`）。

2. **`BaseRunner` 的 dummy decode buffer 漏傳 `pp_proxy_dspark_hidden_size`**
   - **位置**：[base_runner.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/base_runner.py#L129-L157)、[base_runner.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/base_runner.py#L468-L493)、[base_runner.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/base_runner.py#L645-L656)
   - **問題**：`_alloc_dummy_decode_buffers` 與 `alloc_dummy_decode_buffers` 建立 `pp_proxy_tensors` 時**未支援也沒有傳入** `pp_proxy_dspark_hidden_size`（與 `buffers.py` 不一致）。
   - **後果**：當 `_dummy_run`（例如 FlashInfer autotune 或 PP warmup）在 rank 1 執行時，`buffers.pp_proxy_tensors` 缺少 `"dspark_hidden_states"`，會直接觸發上述「禁止缺省前綴」的檢查失敗。
   - **建議修正**：在 `base_runner.py` 的 `_alloc_dummy_decode_buffers` / `alloc_dummy_decode_buffers` 補上 `pp_proxy_dspark_hidden_size=mr.get_pp_proxy_dspark_hidden_size()`，配置 `(max_num_token, pp_proxy_dspark_hidden_size)` 全零 dummy tensor。

3. **Graph 輸出生命週期與切片寬度**
   - **位置**：[decode_cuda_graph_runner.py](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py#L2201-L2210)、[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L1102-L1112)
   - **確認事項**：Rank 0 graph replay 後對所有 `output.tensors` 做 `v[: self.bs * self.captured_req_width]` 切片（`captured_req_width = 4`），且 `SchedulerPPMixin` 會設 `send_proxy_requires_forward_fence = result.can_run_cuda_graph` 並在 `pp_comm_stream` 等待 `self.launch_event`，確保在非同步傳送完成前不會覆寫 graph buffer。
   - **注意**：`DecodeCudaGraphRunner.get_spec_info`（[L2219-L2252](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/decode_cuda_graph_runner.py#L2219-L2252)）與 `BaseRunner._dummy_run`（[L689-L698](file:///tmp/ax-minimax-win-20261210/source/model_executor/runner/base_runner.py#L689-L698)）對 `is_eagle()` 會設定 `CaptureHiddenMode.FULL` 並配一個未使用的 `spec_info.hidden_states`，形狀 `(num_tokens, 3072)`，對 MiniMax 無副作用。

---

### 4. Sampling 與 Draft 詞表對齊

1. **Target 驗證與 Draft 採樣分離**
   - **位置**：[eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1173-L1198)、[eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L2136-L2159)
   - **確認事項**：
     - `EAGLEWorkerV2.verify` 在 rank 1 執行 `run_eagle_verify`，使用目標模型完整 logits 與原生採樣策略。
     - Draft 側在 `topk=1` 且未開啟 `--speculative-use-rejection-sampling` 時走 `fast_topk(probs, 1, dim=-1)`，不需回傳龐大的 `[bs, steps, 200064]` `draft_probs`。
     - 若測試有溫度的採樣（`temperature > 0`），需確認測試基準並未開啟會改變目標驗證分布的插件旗標（如 [plugin.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/plugin.py#L149-L151) 的 `eagle_joint_sampling`），並依 `REPORT.md` 規範比對啟用 EOS 的完整回答品質。

2. **200,064 全詞表 Draft Snapshot 載入**
   - **位置**：[llama_eagle3.py](file:///tmp/ax-minimax-win-20261210/source/models/llama_eagle3.py#L157-L167)、[llama_eagle3.py](file:///tmp/ax-minimax-win-20261210/source/models/llama_eagle3.py#L303-L320)、[eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L392-L408)
   - **確認事項**：`MiniMaxM2Model` 在所有 PP rank 都建立 `embed_tokens`（[minimax_m2.py](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L932-L936)），`lm_head` 則位於最後一級（[L1051-L1057](file:///tmp/ax-minimax-win-20261210/source/models/minimax_m2.py#L1051-L1057)）。因此 rank 1 上 `EagleDraftWorker.init_lm_head()` 共用 target `embed_tokens`（以及在 `draft_vocab_size is None` 時共用 `lm_head`）皆可正常運作；若 draft `config.json` 已明確指定 `draft_vocab_size=200064`，則會從 `safetensors` 載入自有 `lm_head`。

---

### 5. Prefill-to-Verify 轉換

- **位置**：[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L1353-L1375)、[scheduler_pp_mixin.py](file:///tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py#L1559-L1668)、[pp_spec_relay.py](file:///tmp/ax-minimax-win-20261210/source/speculative/pp_spec_relay.py#L55-L101)、[eagle_worker_v2.py](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1696-L1750)
- **關鍵觀察**：
  1. **Prefill 階段就必須傳送 `dspark_hidden_states`**：Rank 1 的 `_forward_prefill_batch`（[L1743-L1749](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1743-L1749)）會立刻執行 `draft_worker._draft_extend_for_prefill`，並把目標模型產出的 `aux_hidden_states` 寫入 draft KV cache。因此 **prefill（`EXTEND`）與 verify（`TARGET_VERIFY`）兩條路徑都必須經由 `dspark_hidden_states` 傳遞 rank 0 前綴**，不可只在 decode graph 傳遞。
  2. **第一輪 verify 的退化列（預期行為）**：在 `contains_last_prefill_chunk` 完成時，rank 0 會將 `batch.spec_info` 設為 `PPSpecRelayInput.degenerate(bonus_tokens=next_token_ids, num_draft_tokens=4)`，因此 prefill 後的第一個 decode/verify 迭代，兩級都會驗證 `[bonus, 0, 0, 0]` 並跳過首輪 `draft()`（[L1609-L1613](file:///tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py#L1609-L1613)），直到該輪 `_draft_extend_for_decode` 與 `PP tail-draft` 完成後，第二輪起才開始送出真正的 3-step draft 鏈。這與原生 `PPSpecRelayInput.merge_batch`（合併進既有 decode batch）完全相容（`topk=1, steps=3` 的 fallback topology 寬度 `parent_width=3`, `top_scores_width=3` 與實測一致）。

---

### 區分：「延伸原生 PP Relay」vs.「更動目標驗證 / 未經檢查接受 Draft 輸出」

| 面向 | 本方案（原生 PP Relay 延伸） | 更動目標驗證 / 未檢查接受 Draft（禁止） |
|---|---|---|
| **跨 stage 資料流** | 僅將 rank 0 原生目標層輸出前綴透過 `PPProxyTensors["dspark_hidden_states"]` 送到 rank 1，並由 `PPSpecRelayInput` 同步請求列的 verify 樹與接受結果。 | 省略跨 stage 特徵傳遞、補零猜測，或讓兩級驗證不同的 token 序列。 |
| **Token 正確性保證** | Rank 1 仍執行原生 `run_eagle_verify`，**每個 draft token 都必須通過 MiniMax M2.7 NVFP4 目標模型的 logits 與採樣規則驗證**；未通過者由目標模型重採樣取代。 | 跳過目標模型驗證直接輸出 draft token、放寬接受門檻或修改目標 checkpoint/採樣分佈。 |

---

### 建議的受控驗證（Constrained Tests）

1. **CPU 單元測試（可先於單機驗證）**：
   - 驗證 `MiniMaxM2ForCausalLM.get_pp_proxy_dspark_hidden_size()` 在 rank 0 回 `0`、rank 1 回 `len(layers_to_capture < start_layer) * 3072`。
   - 驗證 rank 1 `MiniMaxM2Model.forward` 在非 idle 批次缺少 `dspark_hidden_states` 時會明確失敗（不補零），且具備前綴時 `aux_hidden_states` 的拼接順序與 PP1 完全一致。
   - 驗證 `EAGLEWorkerV2.forward_batch_generation` 在 `self._draft_worker is None` 的 verify 與 idle 分支不會觸發 `AttributeError`。
2. **Thor PP2 C1 / C4 實機對照（依 `REPORT.md` 基準）**：
   - 先固定對照組：**原生 decode CUDA graphs + FlashInfer CUTLASS（無 spec）**（`REPORT.md` 基準：C1 `17.31 tok/s` / `428 ms` TTFT、C4 `40.26 tok/s` / `662 ms` TTFT）。
   - 在完全相同的 TP1/PP2、10GbE NCCL、BF16 KV、關閉 TBO / attn DP/CP / adaptive 下，驗證：
     1. Rank log 確認 `TARGET_VERIFY` 走 CUDA graph replay 而非 fallback eager；
     2. 統計 `accept_len` 與預填充轉 verify 首輪是否正常；
     3. 跑完帶 EOS 的完整問答品質測試，確認截斷數與答錯數未惡化後，才將吞吐變化歸因於此插件修改。
