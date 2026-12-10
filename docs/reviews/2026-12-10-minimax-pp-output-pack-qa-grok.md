我先依指定順序讀報告、試驗 diff，以及未改動的 target feature relay，只做靜態審查。

報告與試驗 diff 已對上；接著看 C4 cadence、QSFP 量測，以及未改的 feature relay 與原生 PP 輸出路徑。

本機還有釘住的 SGLang 與已套上試驗的 scheduler。我對照傳送、接收與結果消費路徑，不改檔。

打包的 byte copy 排在本次 forward 的 `q_event` 之後，也排在同一條 `pp_comm_stream` 上的 `isend` 之前。它沒有接上 CUDA graph 的 forward fence。PP2 的 rank 0 會把還原出來、共用一塊 recv buffer 的 view 再打包轉給 rank 1。純 verify 早退不會讀被刪掉的三個 draft extend 張量；會讀到它們的是「沒有 `spec_accept_lens`、卻已經沒有 `draft_hidden_states`」的那條 prefill 重建。

## 串流順序與緩衝區生命期

最後一個 rank 在 forward stream 上記下 `q_event`，然後才呼叫 `_pp_prepare_tensor_dict`。試驗在 `pp_comm_stream` 上等這個 event，再 `contiguous`、`cat`、`isend`。這次 forward 寫進這些張量的內容，copy 看得到。`P2PWork` 抓住的是新的 byte 張量，不是原來的 graph buffer。

Output send 不會設置 `pp_send_done_event`。那個 fence 只在 proxy、而且 `can_run_cuda_graph` 時由 `_pp_commit_proxy_send_work` 建立，下一輪 forward 只等它。多出來的 async slot 讓 `pp_async_batch_depth > 0`，output 改成先交換再 launch。這一輪的 `cat` 只是被排進 comm stream，下一次 graph replay 就可以開始。

Relay 邊界上，程式自己標成 graph 或 prealloc、並且先 `clone` 的是 `parent_list` 與 `top_scores_index`。`spec_next_chain` 直接等於 `next_verify_input.draft_token`，沒有 clone。Eager top-1 的 chain 是當次新配置的 `draft_tokens_topk1`。Graph 路徑的 `draft_tokens` 來自 `cuda_graph_runner.execute`，這份釘住的原始碼裡沒有對應的 runner 本體，無法從這裡證明它已經抄出 graph pool。`draft_probs` 有另外的 clone，註解寫明 graph private pool 會在還握著 view 時被回收。`cat` 若讀到仍屬於該 pool 的 `spec_next_chain`，下一次 draft replay 可以在 copy kernel 執行前覆寫它。Proxy 的 `record_stream` 只打在 proxy 張量上，不保護這條 output。

```1686:1692:/tmp/ax-minimax-win-20261210/source/speculative/eagle_worker_v2.py
                batch_output.next_verify_chain = next_verify_input.draft_token
                # clone(): both come out of cuda-graph-owned buffers under
                # decode replay and would be overwritten before the relay.
                batch_output.next_verify_parent_list = parent_list.clone()
                batch_output.next_verify_top_scores_index = top_scores_index.clone()
```

整數欄位依 element size 由大到小排列，現有的 `int64` 再 `int32` 每個 slice 都對齊。`torch.cat` 讀的是 `contiguous()` 之後的邏輯位元組，接收端用 metadata 裡的 shape 與 dtype 做 view。這兩個 dtype 之外若再加 2-byte 整數，這個「不補 padding」的排序就不再保證對齊。

Metadata 走既有的 CPU group：`send_object` 先 `pickle.dumps`，再送長度與 byte。`P2PWork` 留住這兩個 CPU 張量直到 `wait()`。欄位表不是 CUDA 張量，也不受 `q_event` 約束。

接收端 `recv_tensor_dict` 為 packed byte 張量新配置一塊 buffer。`_ax_unpack_verify_output` 在 `_pp_prep_batch_result` 開頭把每個欄位做成這塊 buffer 的 view。PP2 裡 rank 0 不是最後一個 rank，下一輪 `_pp_send_output_to_next_stage` 會把同一個字典再打包送出，而且這次沒有 `ready_event`。前一次 `irecv` 與這一次 `cat` 都在 `pp_comm_stream` 上，順序本身夠。`copy_stream` 上的 `.cpu()` 則由同一輪的 `d2h_event.synchronize()` 在處理結果前等到。

新的別名問題出在還原之後。`live_rids == fwd_rids` 時，`batch.seq_lens` 被設成 `spec_new_seq_lens` 的 view。`spec_next_chain` 已是 `int64` 時，`chain.to(torch.int64)` 也是同一塊 storage。原生每個鍵各有一塊 recv buffer；這裡相鄰欄位共用一塊。在 rank 0 再打包之前，若有人 in-place 改 `batch.seq_lens`，線上的 `spec_new_seq_lens` 會變，鄰近欄位也會一起變。`PPSpecRelayInput.adopt` 用 `torch.where` 另配記憶體，這條本身不寫回 packed buffer。

`ax_minimax_pp_eagle3.py` 的 proxy 仍是 `msg_type="proxy"` 的 `dspark_hidden_states`。Pack 只掛在 `msg_type == "output"`。Replay 前的 prefix 檢查與 dummy buffer 沒有被這次 diff 碰到。

## 原生仍會讀到被刪欄位的條件

三個 draft extend 張量與同一個 if 裡的 `draft_dsa_topk_indices`，只在 `_pp_prepare_tensor_dict` 看到 `_pp_spec_relay and result.accept_lens is not None` 時刪除。同一條件會寫入 `spec_accept_lens`。接收端在 unpack 之後，只要這個鍵在，就早退；早退區塊不讀 `draft_topk_p`。兩邊都載入這份試驗碼、且 unpack 真的先跑時，純 verify 不會去讀已刪的鍵。

仍會讀的是早退沒發生的那一支：

```1314:1329:/tmp/ax-minimax-win-20261210/source/managers/scheduler_pp_mixin.py
        next_token_ids = pp_outputs["next_token_ids"].to(torch.int64)
        ...
        if "draft_topk_p" in pp_outputs.tensors:
            next_draft_input = EagleDraftInput(
                topk_p=pp_outputs["draft_topk_p"],
                topk_index=pp_outputs["draft_topk_index"],
                hidden_states=pp_outputs["draft_hidden_states"],
                ...
                dsa_topk_indices=pp_outputs.tensors.get("draft_dsa_topk_indices"),
            )
```

後面的 `future_map.stash` 會把 `hidden_states` 放進下一輪。刪除條件只看 `accept_lens`，不看 `forward_mode`。一個結果若同時帶著 `accept_lens` 與 `next_draft_input.topk_p`，發送端會刪掉 hidden states；接收端又因為有 `spec_accept_lens` 而早退，stash 根本不會跑。混合了 extend 與 verify、或最後一個 prefill chunk 在抽樣後仍掛著 draft extend 輸出時，就是這個結果。`is_verify_round` 對 `is_extend_in_batch` 為假，最後一個 rank 本機仍保留 `next_draft_input`，其他 rank 只能從線上重建。

另一個缺口是 unpack 沒跑。NPU 的 `_pp2_only_send_recv_output_tensors_npu` 直接把 prepare 後的字典送進 `send_recv_tensor_dict`，不經過 `_pp_send_dict_to_next_stage`，因此不 pack。Thor 走的是 parity 路徑，不會進這裡。若 output 字典已經被 pack、頂層不再有 `spec_accept_lens` 與 `next_token_ids`，早退不會發生，下一行讀 `next_token_ids` 會 KeyError。

## Prefill、取消、交錯批次的等價檢查

用同一份 NVFP4 權重、greedy、34/28、extra slot，以及 batch size 1、2、4 的 decode graph replay。比較對象是未套這個 diff 的同一映像。

- Prefill 結束後的第一個 decode：逐 token 比對，並比對退化鏈（bonus 加上會被拒絕的 draft）。這個 step 的接受長度本來就會接近 1，不要單獨拿它當等價標準。Prefill 訊息沒有 `spec_accept_lens`，應維持未打包，而且 `draft_hidden_states` 仍在。
- 四個並行請求裡取消一個，取消點落在 verify 已 launch、結果尚未處理時。存活請求的 token id、`seq_lens`、下一輪 chain 與一次原生取消一致；被取消的 rid 不在下一輪 chain 裡。同時看 rank 0 轉送前後的 packed buffer：`spec_new_seq_lens` 的 in-place 寫入不能改到 `spec_next_chain`。
- 交錯：512 與 2,048 token 的 prefill chunk 各自和 decode verify 疊在同一個 ring 上。報告裡把 chunk 加到 2,048 後，C4 的 verify shape 會從 1/2 變成 1/3。每個請求的 token id 要與同 chunk 的原生路徑一致。Output inbox 只依 `msg_type` 分流，prefill 與 packed verify 都是 `"output"`，所以要依序收，不能把上一則的 field meta 套到下一則。
- 陰影一步：八個整數欄位在 dtype、shape、device、值上與原生逐一相同；`accept_lens` 有值時線上不該再出現那三個 draft 張量。Rank 1 第二次 unpack 之後再比一次。Logprob、auxiliary、routed experts 若有打開，應與原生相同。
- 任一請求在第一個 prefill chunk 之後、或取消之後，token id 與原生分歧，就視為失敗。Graph 必須仍是 replay。

## C1、C2、C4 要各量什麼

Recv 次數與吞吐分開記。27 個 rank 0 C4 output-receive span 裡，stock 每次正好 3 個 `c10d::recv_`，one-step、extra slot、34/28 的中位數是 12（6–12）。這是呼叫次數。打包把多個非空整數張量收成 1 個 GPU recv；刪掉的 `draft_hidden_states` 才是位元組。One-step 的寬度是 `bs * 2 * 3072 * 2`。只報中位數會把這兩件事算成同一件事。

同一 NIC、同一映像、stock 與試驗各跑。合格設定是報告裡的 RX 16 µs / 1 frame、原 TX，`NCCL_NET=Socket`，`NCCL_IB_DISABLE=1`，`NCCL_SOCKET_IFNAME=mgbe0_0`。RX/TX 32 µs 那次有一次在記錄結果前逾時，不能拿來當共同設定。原設定復原後 8 B 的中位數是 307.1 µs，第一次原設定是 599.8 µs，所以每輪要記錄實際 coalesce 與兩邊 socket，跑完再確認已復原。

每個 concurrency 單獨報，不要只報 C4。既有 C2 是 stock 27.14 tok/s、one-step 24.14 tok/s，TTFT 525 ms 對 494 ms。C4 的 stock 兩次 boot 差約 6.4%（42.57 與 37.68）。落在這個帶裡的差異不算贏。

每個 concurrency 都沿用報告的協議：兩段 warm-up，接著固定 64 token 的計時 pass，八個請求，排除啟動。C1 與 C4 維持 C1、C4、C4、C1。C2 另外兩段。同時記輸出 tok/s、median TTFT、接受長度，以及 C1 與 C4 的 8/8 客觀題。Profiler 只數 output-receive span 裡的 `c10d::recv_`，rank 0 與 rank 1 都要，因為後者是轉送那一跳。GPU recv 與 CPU group 的兩次 object send 分開。並記每個 output 訊息的位元組。Proxy span 不要算進這個次數。
