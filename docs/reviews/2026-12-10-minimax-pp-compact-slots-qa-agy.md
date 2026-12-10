以下為針對 `compact-pp-slots.diff` 實驗原型之唯讀審查分析（未修改任何檔案、未連線 Thor 主機、亦未啟動任何程式或網路呼叫）。

---

### 1. 跳過 Slot 2 排程（`mb_id == 2`）可能引發的停滯、晚到請求與取消邊界情況

依據 [compact-pp-slots.diff](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/raw/prototypes/compact-pp-slots.diff#L8-L16)，`pp_loop_size == 3` 且 `pp_size == 2`、`self._pp_spec_relay` 為真時，`mb_id == 2` 會跳過 `get_next_batch_to_run(...)` 並強制 `batch = None`，同時斷言 `not (self.running_batch.reqs or self.last_batch is not None)`。此設計有以下邊界風險：

1. **極端合批導致重新退化為 Pipeline 氣泡（Stall）**
   - 若 C4 的 4 個請求在 `mb_id == 0` 一次被全部撈入（單一 microbatch 打包成 size 4），則 `mb_id == 1` 與 `mb_id == 2` 皆無請求可跑。此時 PP2 實際上只有 1 個有效 microbatch 在兩階段間流動，可能重新出現 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L269-L281) 中 depth-0 追蹤到的 ~99.5 ms front-rank 輸出等待氣泡。
2. **晚到請求（Late-Request）的 1/3 環週期延遲與 TTFT 抖動**
   - 若新請求在 `mb_id == 1` 啟動後、`mb_id == 2` 期間抵達，slot 2 雖會執行請求接收（ingest），但因 `not spare_slot` 而無法啟動該請求，必須多等一個 slot 週期直到 `mb_id == 0` 才能排程，可能拉高 C2/C4 的尾端 TTFT。
   - 此外，diff 中 `self._pp_send_capacity_digest()` 仍會在 `get_next_batch_to_run` 之前執行；若容量摘要讓對端誤判有可啟動槽位，或等待佇列在 slot 2 累積卻延遲啟動，需確認不影響兩 rank 對 `batch is None` 的同步預期。
3. **取消（Cancellation）、EOS 與 `last_batch` / `running_batch` 殘留觸發 `RuntimeError`**
   - 當 slot 0 或 slot 1 中的請求於 `mb_id == 2` 期間回傳結果、達到 EOS 或被客戶端取消／中止（abort）時，slot 2 仍參與結果處理與通訊。若任何請求回收、搶佔（preemption）或暫停恢復（`pause_state`）路徑將請求狀態寫入或未清除當前槽位的 `self.last_batch`／`self.running_batch.reqs`，一旦輪到 `mb_id == 2` 就會直接觸發 `RuntimeError("AX compact PP experiment found work in the reserved relay slot")`。
   - 若在中止或空批切換時未同步清理或對齊，[ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L84-L138) 的 `_checked_forward`／`_validated_prefix` 仍會在圖重放前嚴格檢查 `dspark_hidden_states` 的 shape、dtype 與 device，任何殘留或形狀不符都會導致 `RuntimeError`。
4. **雙 rank 狀態分歧風險**
   - 此機制依賴 Rank 0 與 Rank 1 僅憑 `mb_id == 2` 做出完全相同的跳過決定。若在非同步控制訊號或取消事件下，兩 rank 對 `pause_state` 或 `mb_id` 出現一時分歧（一方啟動、一方因 `spare_slot` 跳過），PP 通訊環將會死鎖或超時。

---

### 2. 若實驗組提升吞吐量，必須補齊測試覆蓋的不變量（Invariants）

1. **Slot 2 恆空不變量**：在正常解碼、prefill 分塊、EOS 結束、客戶端取消／abort，以及 `pause_state` 暫停／恢復切換後，進入 `mb_id == 2` 時 `self.running_batch.reqs` 必須為空且 `self.last_batch is None`。
2. **雙 Rank 決策對稱性**：Rank 0 與 Rank 1 在 `mb_id == 2` 必須對 `spare_slot` 與 `batch is None` 達成一致，且環順序、通訊與結果處理皆正常推進不卡死。
3. **Slot 2 晚到請求隔離**：於 `mb_id == 2` 期間送達的請求只進入等待佇列而不觸及 `running_batch`，並能在下一個可啟動槽位（`mb_id == 0` 或 `1`）順利被排程。
4. **取消／Abort 與 EAGLE3 中繼相容性**：當 slot 0/1 發生請求取消時，KV 記帳與 [ax_minimax_pp_eagle3.py](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/ax_minimax_pp_eagle3.py#L113-L138) 的 `_dummy_buffers`／`_checked_forward` 不會因空批或跨槽殘留張量而報錯。
5. **非目標組態完全無介入（No-op）**：當 `_pp_spec_relay` 為偽、`pp_loop_size != 3` 或 `pp_size != 2` 時，`spare_slot` 必須為偽，維持原生排程行為。

---

### 3. 何種觀測結果會證偽「Batch-Packing（批次打包）」假說

實驗不可僅以「單步 batch size 變大」作為服務變好的證據；以下任一觀測皆會證偽該假說：

1. **驗證批次確實變大，但 C4 吞吐量未提升甚至下降**：例如驗證步從 16×bs1 + 8×bs2 轉為較多 bs2（或 bs4），但 C4 output tok/s 仍停留在 ~33.45 tok/s 附近或更低（符合 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L383-L428) 指出 grouped CUTLASS GEMM 接近記憶體頻寬上限、驗證更多 rows 成本隨之上升的現象）。
2. **請求過度集中單一槽位而重現管線氣泡**：若 trace 顯示多數請求被擠進同一槽位、另一啟動槽位經常為空，且 Rank 0 host output wait 從 ~11 ms 回升至接近 ~99.5 ms。
3. **實測 batch-size 分佈未改變**：與 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L333-L340) 先前將 worker 請求上限調高至 8 的對照組類似，若 trace 仍維持 16×bs1 與 8×bs2，代表跳過 slot 2 並未改變實際的微批次切割。
4. **C4 差異來自其他變因或伴隨代價**：例如實際 acceptance counters（每步推進 token 數）發生偏移、僅在 C1/C2/C4 其中之一出現波動且在重複開機變異範圍內，或造成明顯的 TTFT 惡化。

---

### 4. 引擎效應與暫時性 NIC 調校之區分、以及品質門檻

- **嚴格區分引擎修改與暫時性 NIC 設定**：依據 [REPORT.md](file:///Volumes/Ext16TR0/code/ax-engine-sglang/results/minimax_thor_speed/REPORT.md#L441-L478)，QSFP（`mgbe0_0`）暫時性的 RX-only 中斷節流設定（RX 16 µs / 1 frame）已單獨將 8 B / 6 KiB NCCL socket all-reduce 延遲大幅壓低（8 B 由 599.8 µs 降至 ~198–200 µs）。因此，兩槽位啟動原型必須與「相同 RX-only 設定下的三槽位啟動組」及「相同 RX-only 設定下的 stock SGLang」進行同基準對照，並檢核兩 rank 的圖重放與 socket 證據，不得將跨 NIC 設定的差異歸因於排程器改動。
- **同負載品質下降視為失敗**：在 C1/C2/C4 固定輸出、warm-up、TTFT、實際 acceptance counters 與獨立客觀答案檢查（先前記錄為 8/8 正確且完整）中，只要出現任何同負載下的品質退步，無論吞吐量是否上升，皆應判定該實驗失敗。
