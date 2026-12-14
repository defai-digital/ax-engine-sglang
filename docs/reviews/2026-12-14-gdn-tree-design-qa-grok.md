我先按指定順序讀報告與程式，只根據這次讀到的內容判斷 `194721900035` 的預填與批次樹設計。

報告裡 B200 預填圖與 Thor 批次樹的量測點已經對上。接著讀預填圖、狀態池與批次樹的實作。

這份設計可以做，但現在的程式還不能直接套上 SGLang 1.0.0。預填圖在預設路徑上會在擷取時失敗；批次樹的精確前綴回讀會把整條 stream 同步掉。兩處都要先守住正確性，再在 1.0.0 上重測。`results/b200_sglang_v1_speed` 的吞吐是 `AX_GDN_PREFILL_GRAPH=0` 的整條路線，Thor 報告裡約 4% 的輪時增加來自自適應節點統計的回讀，都不是這次改動的加速幅度。

## 1. 預填鉤子被整段換掉，狀態仍走已移除的 API

直接觀察：`extend_in_graph` 仍呼叫 `req_to_token_pool.mamba2_layer_cache`（`ax_gdn_prefill_graph.py` 約第 142 行）。B200 報告寫明 SGLang 1.0.0 的擷取因此失敗，replay8 與 tree32 都要把 `AX_GDN_PREFILL_GRAPH=0` 才能啟動。同檔的 `pool_state_dtype` 仍看 `req_to_token_pool.mamba_pool`，而 `ax_gdn_verify_views.py` 的 1.0.0 路徑已經改走 `backend.state_pool`。`defaults.py` 在 SM100、GDN 目標上仍預設把這個旗標打開。

`install()` 會無條件換掉 `supports_prefill_graph_extend`、metadata 的建立與更新、`init_forward_metadata` 和 `forward_extend`。允許條件不成立時，新的 `supports_*` 回傳 false。若 1.0.0 的 GDN 已有 Triton 預填擷取，這條原生路徑會一併消失。模組註解仍按 0.5.23 撰寫，說 GDN 沒有這些鉤子；「原生已有 Triton 擷取、metadata 更新與 eager 清除」是這次設計的前提，指定檔案裡看不到該實作。

修正：只在 SM100 目標模型、FlashInfer 預填、連續 fp32、沒有 MIS、沒有 extra buffer 時走 AX。層狀態用 `state_layer_cache(layer.layer_id)`，slot 與這一層的 conv／temporal 來自同一次上游轉換。條件不符時呼叫安裝前保存的原生方法，並保留原生的 eager 清除。`fill()` 裡對 `_init_target_verify_qkv_routing` 的呼叫維持在驗證路徑，預填重播不要改寫驗證路由。`fc1_fused.py` 的 `track_checkpoint` 與 v1 `ForwardStateSlots` 拒絕是提交期的 checkpoint，預填閘門要另判池上的 extra checkpoint；有則留在原生路徑。在新路徑通過同版對照之前，預設維持關閉。

驗證：同一 1.0.0 wheel 上，允許條件成立時服務能完成擷取；bf16、非連續池、MIS、extra checkpoint、非 FlashInfer 時，原生鉤子仍被呼叫且服務可啟動。對照組是同版、`AX_GDN_PREFILL_GRAPH=0`。

可推翻的測試：若此 wheel 的 GDN 根本沒有預填圖鉤子，則「委派原生」沒有對象，但移除 `mamba2_layer_cache` 仍是啟動的必要條件。若 `state_layer_cache` 的位址與現有 `get_mamba_indices` 指向同一塊連續 fp32，且逐層比對與 eager 一致，可以保留現有 slot 轉換。

## 2. 截短輸出、填充列與重播尚未在 1.0.0 的靜態緩衝上核對

直接觀察：`extend_in_graph` 把 conv 輸出切到 `mixed_qkv.shape[0]`，再依 `pad_mask` 把邏輯 token 之後的列清成 0。預設 `break` 的 `launch_exact` 只用實際序列的 `cu_seqlens`／`state_indices` 前綴。`graph` 模式的 `launch_padded` 會把負 slot 夾到 0，註解假設 slot 0 永不掛請求，且空序列不改狀態。`fill()` 以 non-blocking H2D 更新同一組靜態表，`num_seqs` 是 Python 整數，由 segment 之間的 eager 啟動讀取。CPU 測試只檢查表內容與 view 選擇，沒有對上真實 backend。

推測：1.0.0 若把靜態 bucket 的尾列當成有效輸出，或在另一條 stream 上啟動 FlashInfer，則尾列舊值或尚未完成的 H2D 會進入後續層。slot 0 若可分配給請求，`graph` 模式會讀寫該請求的狀態。

修正：AX 路徑維持 `break`。回傳形狀與 eager 相同，bucket 尾列為 0，未參與的 slot（含 slot 0）狀態與進入前逐 bit 相同。H2D 與 FlashInfer、conv 排在同一條 stream；若原生時序把它們拆開，在啟動前記錄 event。重播只更新既有緩衝，不重建 view。

驗證：同一 bucket 先跑短批次再跑較長批次，比對輸出、conv、ssm，以及未使用 slot。`graph` 模式在這項通過前不啟用。

可推翻的測試：若短批次在大 bucket 中與 eager 逐元素一致，且重播後 slot 0 不變，這項可降為回歸測試，不必擋預設。

## 3. 精確前綴的非同步複製必須在這輪批次凍結之後排隊

直接觀察：`fc1_branch64.py` 的 `_verify_batched` 在 `BatchedLatticeBuilder` 重播之後才做 `prefix.detach().to('cpu')`。這會等掉已排隊的建樹與 cache loc，而不只是幾個 int64。註解寫明 FlashInfer 要用與 device 相同的 host 偏移，排程器鏡像可能落後一輪。`worker_gen.py` 是在草稿 token 與 `prefix_lens` 都已經在手時才進入 `verify_branch`。`ax_chain.record_nodes` 的做法是複用 pinned 緩衝、在同一條 stream 上 `copy_`、再記錄 event；前綴路徑沒有這組物件。

推測：若在草稿模型改寫 `prefix` 之前就複製，或來源是下一輪 CUDA graph 會重用的 `new_seq_lens`，DMA 會讀到半新的長度。若在複製之後、`plan()` 之前重排請求，host 向量會與 `req_pool_indices` 錯位。

修正：在 `_verify_batched` 入口、請求順序已與 `plan()` 使用的 `prefix` 一致時，把長度複製到私有 pinned 緩衝並記錄 event；不要用上一輪 `on_publish` 的儲存。建樹仍排在複製之後、同一條 stream。`plan()`、`host.sum()`、mask 上界計算之前只同步該 event，不要同步整條 stream。event 未完成或緩衝不可用時，退回這一行阻塞複製，不要退回 `seq_lens_cpu` 鏡像。`finally` 仍恢復鏡像。

驗證：兩筆以上、前綴長度不同的貪婪批次，同步後 `host` 與 device `prefix` 一致；遮罩起點、KV loc、接受 token、循環狀態與阻塞版相同。故意在複製未完成時讀 pinned 緩衝應被 event 擋住。可與 `test_btree.py` 裡節點統計「複製飛行中不得讀 device」的寫法相同，但前綴不允許晚一輪再讀。

可推翻的測試：若草稿前 `prefix` 已是本輪最終長度且儲存直到 `plan()` 都不會被重用或重排，複製點可以再提前，與草稿重疊。目前指定程式只保證 `verify_branch` 入口的那份張量。

## 4. Triton 上界與 FlashInfer 的 host 偏移不是同一條路徑

直接觀察：`ax_fast.tree_mask` 是單請求；host 上界只決定啟動長度，列寬用 device 前綴，Triton 用 GPU indptr 讀真實長度。`ax_btree.tree_mask` 把第 b 個區塊放在實際前綴的累加位置，緩衝大小才用上界。`_verify_batched` 沒有 Triton 分支，`plan()` 與 `EagleVerifyInput.seq_lens_cpu` 一律拿到這份 host 長度。

因此批次樹不能把上界直接交給規劃器。任一較早請求的上界大於實際前綴時，規劃器的區塊起點會偏離 kernel 寫入的位置。FlashInfer 維持精確 host 長度。只有完全不讀 CPU 長度、indptr 也來自 device 前綴的 Triton 路徑，才可以用上界當緩衝與啟動尺寸；該路徑不得再把上界寫進 `seq_lens_cpu`。

驗證：兩請求，上界大於實際前綴，比對 `tree_mask_reference`、kernel 起點與規劃器讀到的偏移。FlashInfer 這組必須三者相同。現有 `test_mask_blocks_follow_each_prefix` 只測參考實作且上界等於實際長度，蓋不住這個差。

可推翻的測試：若 1.0.0 的 Triton 驗證打包器仍用 `seq_lens_cpu` 算多請求起點，上界路徑應整段保留阻塞精確回讀。

量測順序：先做上述正確性。接著在同一 1.0.0、同一模型上，把「原生 Triton 預填擷取」與「AX FlashInfer、分段啟動」分開記 host 時間與 GPU 時間，對照 `AX_GDN_PREFILL_GRAPH=0`。預填圖的舊主機耗時是 0.5.23。批次樹先量 `plan()` 的 host 時間能否與建樹 graph 重疊，再看端到端；伺服器之間約 1% 的差已出現在 Thor 報告。節點數表與自適應探針會改接受率，不要放進同一輪對照。
