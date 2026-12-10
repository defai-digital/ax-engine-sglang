以下為針對 MiniMax PP2 單步 tail relay 實驗性最佳化（`AX_MINIMAX_PP_EAGLE3_TAIL`）的唯讀審查結果。

---

### 1. 遺漏的原生副作用或安全閘門（含程式碼證據）

1. **快路徑提早 `return`，跳過原生 `batch.spec_info = batch_output.next_draft_input` 賦值**
   - 位置：[ax_minimax_pp_eagle3.py#L183-L191](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L183-L191)
   - `_install_tail` 將提早返回點插在 `next_input`（即 `batch.spec_info = batch_output.next_draft_input`）**之前**：
     ```python
     next_input = "            batch.spec_info = batch_output.next_draft_input\n"
     ...
     (next_input,
      "            ax_tail = _ax_minimax_pp_tail_proposal(self, batch_output)\n"
      "            if _ax_minimax_pp_tail_apply(ax_tail, batch_output):\n"
      "                return batch_output\n" + next_input, 1),
     ```
   - 在 `mode == "fast"` 時，`_ax_minimax_pp_tail_apply` 回傳 `True` 並直接 `return batch_output`，導致 rank 1 上 `batch.spec_info` **沒有被更新為 `batch_output.next_draft_input`**，而是保留上一輪的舊 `EagleVerifyInput`。若排程器、請求中止／完成處理或未來的 `--pp-async-batch-depth 1` 在 `forward_batch_generation` 返回後讀取 `batch.spec_info`，就會讀到過期物件。

2. **缺少 PP2 / 末段 rank 的執行期安全閘門**
   - 位置：[ax_minimax_pp_eagle3.py#L262-L265](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L262-L265)、[ax_minimax_pp_eagle3.py#L149-L152](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L149-L152)
   - `install()` 直接在 `MiniMaxM2ForCausalLM` 類別上設定 `_ax_minimax_pp_eagle3 = True`，而 `_tail_proposal` 只檢查 `getattr(model, "_ax_minimax_pp_eagle3", False)`，未檢查 `pp_group.world_size == 2` 或 `pp_group.is_last_rank`（對照 `_set_capture` 有檢查 `world_size == 2`）。在目前 PP2 部署下 rank 0 不會進 `EAGLEWorkerV2`，但若未來在非 PP2 或異常路徑觸及 `EAGLEWorkerV2`，此旗標無法區分是否為 PP2 末段。

3. **缺少對 `parents` / `scores` / `hot_token_id` / `topk_index` 的 dtype、device 與邊界檢查**
   - 位置：[ax_minimax_pp_eagle3.py#L159-L174](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L159-L174)
   - `_tail_proposal` 僅檢查 `roots.ndim == 1`、`0 < n <= min(parents.shape[0], scores.shape[0])`、`inp.topk_index.shape == (n, 1)`、`inp.topk_p.shape == (n, 1)`、`parents.shape[1] == 0`、`scores.shape[1] == 1`，以及對 `inp.topk_p` 呼叫 `check_probs`（即 `maybe_detect_nan`）。
   - 未檢查：
     - `roots`、`inp.topk_index`、`draft.hot_token_id`、`parents`、`scores` 彼此之間的 **dtype 與 device 一致性**。
     - `inp.topk_index` 是否為整數型別且在 `[0, draft.hot_token_id.shape[0])` 範圍內；若越界，在 CUDA 上 `draft.hot_token_id[proposal]` 會觸發非同步 device-side assert 而非清楚回退或報錯。

4. **`shadow` 比對缺少對原生欄位為 `None` 的防呆**
   - 位置：[ax_minimax_pp_eagle3.py#L211-L216](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L211-L216)
   - `compare` 直接對 `native` 的三個張量存取 `.dtype` 與 `.device`，若原生輸出任一欄位為 `None`，會拋出 `AttributeError` 而非明確的 `RuntimeError`。

---

### 2. 即使 `shadow` 相等性通過，仍可能存在的形狀、生命週期或取樣 Bug

1. **`shadow` 模式不會驗證「提早 `return` 跳過原生區塊」的正確性**
   - 在 `mode == "shadow"` 下，`_ax_minimax_pp_tail_apply` 回傳 `False`，因此原生 `batch.spec_info = batch_output.next_draft_input`、CPU `seq_lens` 拷貝、cache window 規劃與 `EagleVerifyInput` 建構**全部仍會執行**；`compare` 只驗證三個輸出張量（`next_verify_chain`、`next_verify_parent_list`、`next_verify_top_scores_index`）逐元素相等。
   - 這代表 `shadow` 通過**無法測出 `fast` 模式下跳過 `batch.spec_info = batch_output.next_draft_input` 所造成的物件生命週期問題**：舊的 `EagleVerifyInput` 及其參考的張量／緩衝區會持續掛在 `batch.spec_info` 上直到下一輪才被覆蓋（推論：在 `--pp-async-batch-depth 1` 或中途請求結束／重組 batch 時可能讀到過期 `spec_info`）。

2. **預配置緩衝區 `_topk1_parents_prealloc` / `_topk1_score_indices_prealloc` 的內容假設**
   - 位置：[ax_minimax_pp_eagle3.py#L163-L174](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L163-L174)、[test_minimax_pp_eagle3.py#L133-L150](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/tests/test_minimax_pp_eagle3.py#L133-L150)
   - `_tail_proposal` 透過 `.clone()` 避免了「回傳後外部再改動預配置緩衝區」的 aliasing 問題（單元測試已覆蓋 `scores.fill_(7)`）。
   - 但反過來，`_tail_proposal` **假設這兩個預配置緩衝區在進入前永遠維持預期的常數值（例如 `scores` 全為 0）**。若在更長的多輪生成中，有任何中間步驟（例如某個 fallback 路徑或非 topk=1 暫態）曾寫髒 `_topk1_score_indices_prealloc` 且未歸零，而原生路徑是每次重建或覆寫該張量，那麼在原生路徑或單獨測試中未必立即顯現，但在 `fast` 模式下會把髒資料克隆並送給 rank 0。

3. **`roots` 與 `hot_token_id` 發生隱式型別提升（dtype promotion）風險**
   - 位置：[ax_minimax_pp_eagle3.py#L171-L173](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L171-L173)
   - `torch.cat((roots.unsqueeze(1), proposal), dim=1)` 若 `roots`（`bonus_tokens`）與 `proposal`（`topk_index` 或 `hot_token_id[proposal]`）dtype 不同（例如 `int32` 與 `int64`），會自動提升型別。只要與原生 `next_verify_chain` 的實作細節在某個分支不同（例如 `hot_token_id is None` 時 `topk_index` 與 `hot_token_id` dtype 不同），`fast` 模式下送出的 `next_verify_chain` dtype 就可能與 rank 0 PP 接收端預期不符。

4. **非 greedy 取樣設定下的語意邊界**
   - `_tail_proposal` 僅以 `eagle.get_spec().speculative_use_rejection_sampling` 作為取樣模式開關；若在啟用溫度／top-p／top-k 取樣（如 [REPORT.md#L144-L146](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L144-L146) 提到的 MiniMax 建議參數）但 `speculative_use_rejection_sampling` 未開啟的組態下，雖然三個輸出張量與原生 greedy 驗證路徑一致，仍需注意該門檻是否完全等同於「無隨機取樣」。

---

### 3. 區分「有效延遲修復」與「無顯著增益」的最小測試

從 [REPORT.md#L240-L245](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L240-L245) 來看，C4 配對 trace 顯示：
- Rank 0 target GPU step（batch size 2）：30.7 ms（stock）vs 43.9 ms（one-step AX EAGLE3）
- Rank 1 target GPU step（batch size 2）：37.7 ms（stock）vs 47.0 ms（one-step AX EAGLE3）
- Rank 1 draft extend GPU span：3.3 ms
- **Rank 0 host 等待 pipeline output**：**9.1 ms（stock）vs 99.5 ms（one-step AX EAGLE3）**

要確認 `fast` 模式省下的「rank 1 尾端 CPU `seq_lens` 拷貝＋cache 規劃＋`EagleVerifyInput` 建構」是否真的能壓低那 99.5 ms 的阻塞等待，最小且具決定性的實驗如下：

- **成對 A/B 比較（同機、同 image、同一個 32K draft 1-step 設定，固定 `--pp-async-batch-depth` 為 0，不與 depth-1 實驗混測）**：
  - **對照組（A）**：`AX_MINIMAX_PP_EAGLE3=1`、`AX_MINIMAX_PP_EAGLE3_TAIL=off`（不可用 `shadow`，因 `shadow` 會同時跑兩套加上 `torch.equal` 同步）。
  - **實驗組（B）**：`AX_MINIMAX_PP_EAGLE3=1`、`AX_MINIMAX_PP_EAGLE3_TAIL=fast`。
- **最小負載與量測指標**：
  - 使用與 [REPORT.md#L11-L13](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L11-L13) 相同的固定 token-ID 負載，只跑 **C4**（2 個 warm-up 視窗 + 2～4 個計時 pass，每 pass 8 requests × 64 output tokens），外加一次短 C4 profiler trace（或針對 Rank 0 host output-receive span 與 Rank 1 `draft_extend` 後至 PP send 的 host span 打點），以及 C1 快速確認無退化。
- **判讀標準**：
  - **有效延遲修復**：B 組相對於 A 組，Rank 1 `draft_extend` 後的 host span 與 Rank 0 的 99.5 ms output-receive span 出現明確下降（數 ms 至十數 ms 以上），並轉化為超越 boot-to-boot 波動（[REPORT.md#L79-L81](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L79-L81) 觀察到 stock C4 兩次 boot 差距約 6.4%）的可重複 C4 tok/s 提升。
  - **無顯著增益**：Rank 0 host wait 仍停留在 ~90–100 ms 且 C4 tok/s 落在雜訊範圍內；這表示瓶頸在於 PP pipeline bubble、雙 rank target GPU 步長放大（+10～13 ms）或序列化 microbatch 排程，而非 rank 1 的 `EagleVerifyInput` 建構成本，後續應將重點放在獨立的 `--pp-async-batch-depth 1` 實驗。
