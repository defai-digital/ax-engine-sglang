以下為針對 MiniMax PP2 驗證輸出打包試驗（`packed-pp-output.diff`）的唯讀審查回覆。

---

### 1. 傳輸生命週期與串流順序（Stream Ordering）

依據 [packed-pp-output.diff](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/packed-pp-output.diff#L19-L54) 與 [packed-pp-output.diff](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/packed-pp-output.diff#L1132-L1139)：

* **發送端（Rank 1）與 Graph-Owned 輸出緩衝區**：
  * `_ax_pack_verify_output(tensor_dict)` 在 `with self.pp_comm_stream_ctx:` 內且於 `wait_event(ready_event)` **之後**執行，因此 `tensor.contiguous()` 與 `torch.cat(values)` 會在 `pp_comm_stream` 上等待驗證／CUDA graph 計算串流完成寫入後才讀取來源張量。
  * `torch.cat(values)` 會配置一塊全新的 `torch.uint8` 張量 `packed`；這使後續的 `send_tensor_dict` 只傳送 `packed` 而不直接持有 graph-owned 輸出緩衝區的指標，反而縮短了 graph-owned 緩衝區被讀取的視窗（只需撐到 `torch.cat` 完成，而非整個 NCCL send 完成）。
  * **潛在風險**：若計算串流在下一次 graph replay 前沒有等待 `pp_comm_stream`（或 `send_output_work`）完成 `torch.cat`，仍會覆寫 graph-owned 緩衝區；此外，`tensor_dict` 被區域變數覆寫成 `replaced` 後，若 `send_tensor_dict` 為非同步且底層通訊未對 `packed` 呼叫 `record_stream`，`packed` 在 Python 參照釋放後可能提前被 CUDA caching allocator 回收（標準 `ProcessGroupNCCL` 會對 NCCL stream 呼叫 `recordStream`，但仍依賴 `send_output_work` 的生命週期管理）。
  * **對齊與型別**：依 `-element_size()` 排序使 `int64`（8 bytes）在前、`int32`（4 bytes）在後，配合 `torch.cat` 基底位址對齊，可確保所有切片對齊而不需額外 padding。

* **接收與轉發跳點（Receive-and-Forward Hop，Rank 0）的 Metadata 與 View 生命週期**：
  * `_AX_PP_META` 為純 Python list of tuples（透過 Gloo CPU group 序列化傳遞），每步獨立反序列化，無跨步緩衝區別名問題。
  * `_ax_unpack_verify_output(pp_outputs.tensors)` 在 [packed-pp-output.diff](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/packed-pp-output.diff#L1284-L1290) 彈出 `_AX_PP_META` 與 `_AX_PP_BYTES` 後，以 `packed[offset:offset + size].view(dtype).view(shape)` 重建各欄位。這些欄位皆為共享同一塊 `packed` `UntypedStorage` 的 **view**（各自落在互不重疊的 byte 區間）：
    * **優點**：只要任一個解包後的張量仍存活，整個 `packed` 的 GPU storage 就會保持存活，不會出現懸空指標（dangling pointer）。
    * **代價與限制**：整塊 `packed` 的 GPU 記憶體必須等到生命週期最長的欄位被回收才會釋放；除第一個欄位外，其餘欄位的 `storage_offset()` 皆非 0（雖然切片本身是 contiguous），若有下游 C++/CUDA 擴充或序列化程式碼假設 `storage_offset == 0` 或比對 `untyped_storage().nbytes()` 與 `tensor.nbytes()` 則會出錯。
    * **串流同步前提**：`_ax_unpack_verify_output` 只建立 view（不啟動 CUDA kernel），因此進入 `_pp_prep_batch_result` 讀取這些張量前，呼叫端必須已確認 `pp_comm_stream` 的 `recv_tensor_dict` 完成並與目前計算串流同步，否則計算串流讀取 view 時會與 NCCL recv 發生資料競爭。

*(註：[ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L127-L139) 的 `_checked_forward` 與 `_dummy_buffers` 僅處理輸入端 `dspark_hidden_states` proxy，不受此輸出打包影響。)*

---

### 2. 原生程式碼仍可能讀取已移除欄位的條件

在 [packed-pp-output.diff](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/packed-pp-output.diff#L1083-L1088) 中，發送端以：
```python
and not (self._pp_spec_relay and result.accept_lens is not None)
```
省略了 `draft_topk_p` 與 `draft_topk_index`。此條件**未檢查** `batch.forward_mode`、`spec_algorithm` 細節或 `spec_next_chain` 是否存在。以下任一情況都可能導致 Rank 0 原生 `_pp_prep_batch_result` 未走早退分支（early return）而去讀取已被移除的 `draft_topk_p`／`draft_topk_index`（引發 `KeyError`）：

1. **發送端條件與 Rank 0 早退條件不一致**：若批次具備 `result.accept_lens is not None`，但 Rank 0 的 `_pp_prep_batch_result` 還額外要求其他條件才早退（例如要求 `batch.forward_mode.is_target_verify()`、特定 `spec_algorithm`、或 `spec_next_chain is not None`，而該步因某種退回／部分完成／非 EAGLE3 投機模式導致該條件不成立），Rank 0 就會繼續往下讀取 `draft_topk_p` 與 `draft_topk_index`。
2. **雙 Rank 組態不一致（Skew）**：若 Rank 1 啟用了 `_pp_spec_relay` 而 Rank 0 未啟用（或相反），發送端省略了 `draft_topk_p`／`draft_topk_index`，接收端卻執行原生完整讀取路徑。
3. **非驗證階段但 `accept_lens` 被預填／殘留**：在混合或例外流程（如部分請求被 abort／retract）下，若 `result.accept_lens` 非 `None` 但批次在 Rank 0 被當作非純 verify 處理，亦會觸發未預期讀取。

---

### 3. Prefill 後、取消（Cancellation）與交錯批次的端到端等價性檢查

建議以「未打包的 `_pp_spec_relay` 基準」對照「打包試驗組」（同一確定性 greedy 工作負載），驗證以下三類情境：

1. **Prefill 之後（Prefill → 首輪 Verify → Decode 轉換）**：
   * 測試超過單一 chunk（例如 >512 tokens）的 prefill 接續多步 decode。
   * 確認 prefill 階段（`result.accept_lens is None`）**不會**觸發打包且仍正常保留 `draft_topk_p`／`draft_topk_index`；進入首輪 target-verify 後切換為打包並於 Rank 0 正確解包。
   * 比對每個請求的輸出 token IDs、`accept_lens` 與 `spec_new_seq_lens` 與未打包基準逐 token 一致。

2. **請求取消（Cancellation / Abort / Preemption）**：
   * 在 C2／C4 併發且啟用 `--pp-async-batch-depth 1` 時，於首輪 prefill 後或 verify 途中隨機取消部分請求。
   * 確認同批或後續存活請求不發生 `_AX_PP_META`／`_AX_PP_BYTES` 殘留、不因批次縮減或 `accept_lens` 狀態變化引發 `KeyError` 或 `pp_comm_stream` 死鎖，且存活請求的 greedy 輸出與基準一致；同時檢查重複取消後 GPU memory 使用量無持續上升（確認 `packed` storage 隨 view 正常釋放）。

3. **交錯批次（Interleaved Batches：Prefill 與 Verify 穿插、變動 Batch Size）**：
   * 以錯開時間（staggered）發送請求使微批次交替出現 prefill（未打包）與 target-verify（打包），並覆蓋不同的 verify batch size（1、2、4，對應不同 CUDA graph bucket 與不同 `packed` 大小）。
   * 確認未打包與打包結果在 `pp_outputs.tensors` 中不會互相汙染、不同 batch size 下 `_ax_unpack_verify_output` 的切片位移與形狀皆正確，且整體輸出與未打包基準完全等價。

---

### 4. 量測「接收次數減少」與「C1 / C2 / C4 各自服務吞吐量」的證據建議

依據 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L450-L496)，所有對照組（打包試驗組、未打包 AX 基準組、調校後 stock SGLang）必須使用**完全相同的 NIC 設定**（例如雙機 `mgbe0_0` 皆套用相同的 RX-only 測試設定 `RX 16 µs / 1 frame`，並在測試前後驗證介面設定未變）。

* **證據 A：接收次數減少（單獨擷取的認證 Trace，不混入計時）**
  * 在 C1、C2、C4 各別擷取 Rank 0（與 Rank 1）的 trace，統計每個 Rank-0 output-receive span 內的 `c10d::recv_`（及發送端 `c10d::send_`）呼叫次數的中位數與範圍（對照題述的 27 個 C4 span 中位數 12 次、範圍 6–12 次，以及 stock 的 3 次）。
  * 記錄驗證步的 `_AX_PP_META` 欄位數與 `packed.nbytes`，證明 8 個 `int32`／`int64` 張量已合併為 1 次張量收發且 `draft_topk_p`／`draft_topk_index` 未被送出。
  * 同時記錄同一份 trace 中的 **Rank 0 等待管線輸出 host span** 與 **Rank 0／Rank 1 target GPU step span**，以判斷減少 `c10d::recv_` 次數是否實際縮短 Rank 0 的等待時間。

* **證據 B：C1 / C2 / C4 各自獨立的服務吞吐量與品質對照**
  * **分開報告 C1、C2、C4**：不要只看混合或單一併發數據；依 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L11-L16) 的協定（暖機後執行多輪計時 pass、固定 8 請求 × 64 output tokens），分別報告 C1、C2、C4 的 **output tok/s** 與 **median TTFT**（含各 pass 離散度，因報告顯示跨開機 C4 可有約 6.4% 波動）。
  * **記錄投機接受率與實測批次分布**：在 C1、C2、C4 各別記錄實際的 average accepted tokens per verify step 與各 batch size（`bs=1/2/4`）出現次數，避免將批次形狀改變誤判為打包帶來的加速。
  * **計時後品質檢核**：每組開機計時結束後維持既有 8/8 完整正確回答檢核，確認未引入靜默品質退化。
