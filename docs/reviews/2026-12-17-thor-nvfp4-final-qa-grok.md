沒有阻擋預設路線的缺陷。Qwen4 的 CUTLASS 自動選擇與 Tendem 的即時 lattice 緩衝可以出貨。確定性推論仍不應視為已合格的設定檔，融合樹搜尋維持預設關閉。

1. **假設。** `_plan_qwen4_thor`（`defaults.py`）在 `handle_cuda_graph_config` 才宣告 FlashInfer，並在環境變數仍空白時把 `SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM` 設為 0。`resolve_attention` 會丟棄一切不是 SM110 tree Triton 的 attention 選擇。若 attention 在這個宣告可見之前就已決定，或 DeepGEMM 旗標在 hook 之前就被讀走，啟動仍會先試 FA3，再在 K=8192 的 HC matmul 進入不受支援的 DeepGEMM。手動同時關閉兩者後，8 個 32-token 提示在 C1 與 C4 各兩輪一致。自動路徑與較大測試尚未完成。最小修正是在 attention hook 宣告 FlashInfer，並在 Python 啟動前匯出該變數。確定性 Qwen4 先不要出貨。

2. **假設，僅 opt-in。** `warmup_search` 只在擷取前用當下 lattice 與 `beam_tree_batched` 比對一次；失敗會關掉該圖。之後 `LatticeBuffers.check` 只在 CPU 比對擁有者、位址、shape、stride、dtype 與 device，重播沒有裝置同步。`_tree` 的祖先位元已改為 `tl.uint32`，node 31 的位移有定義。若之後的 lattice 與 PyTorch 的兩次 top-k 不一致，會靜默產生錯誤的樹。裝置上 786 列 trace 與 40 組含平手的合成輸入相符，但沒有端到端加速。維持 `AX_BTREE_FUSED_BUILD=0`。

現有 fast 與 verified、明確的 MoE 或 attention 覆寫，以及非 SM110 或非單 GPU 的啟動都沒有被這兩個預設改道。Draft vocabulary 僅在穩定 HC、非確定性、全貪婪且最近 64 個已提交 id 都落在子集時，重播獨立的 FlashInfer 圖；否則用完整 head。BF16 走 1,024 列 view，top-k 只吃最後 384 欄，並在權重儲存區被替換時拒絕重播。這條維持 opt-in。
