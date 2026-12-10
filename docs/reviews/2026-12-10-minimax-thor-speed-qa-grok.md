我先按指定順序讀量測報告、基準程式與攔截路徑，再看 SGLang 原始碼裡的 MiniMax 與 pipeline-parallel 行為，全程只讀不改。

要追上這次 vLLM 的 16.74 與 38.04 output tok/s，先改上游啟動選項，不要先做 AX 融合。單客戶端每 token 約 155 ms、四客戶端總吞吐卻升到 5.3 倍，差距主要在每層的 NVFP4 MoE 與 eager launch，不在 QK RMSNorm。QK 融合是另一個預設關閉的 AX 改動，而且要等上游選項定案後再量。

這次兩邊都是 eager：SGLang 明確關掉 CUDA graph，vLLM 0.34.0 走自己的 eager executor，MoE 用 weight-only Marlin NVFP4。PP2/TP1、同一份 M2.7 NVFP4、10GbE 上的 NCCL socket 都固定。TP1 不會走進 `SGLANG_USE_FUSED_PARALLEL_QKNORM`；那條上游融合只在 `attn_tp_size > 1` 時啟用。

## 1. 三個速度假設

### 1. MoE Marlin：上游旗標

vLLM 在這兩台 Thor 上選了 weight-only Marlin NVFP4 MoE，SGLang 1.0.0 用的是 FlashInfer CUTLASS FP4 與 CUTLASS MoE。SGLang 的自動選擇只在 compute capability 落在 `[8.0, 10.0)` 時才把 MoE 換成 Marlin；Blackwell 上要明確指定 `--moe-runner-backend marlin`。dense GEMM 是另一個旗標 `--fp4-gemm-backend marlin`，而且 `group_size` 必須是 16，否則載入權重時會直接報錯。

這最能解釋「兩邊都 eager、C1 仍差 2.60 倍、C4 只差 12%」：小 batch 的 MoE GEMM 占每層時間，batch 變大後 CUTLASS 會追上來。

可證偽測試：圖仍關閉，只加 `--moe-runner-backend marlin`，其餘與報告相同（同一映像、兩台主機、同一 checkpoint、凍結 token id、seed 42、64 token、C1 與 C4）。啟動日誌必須證明走了 Marlin，而且沒有 `w1_weight_scale_2 must match w3_weight_scale_2`。Marlin 會把 gate/up 收成同一把 scale，兩把 scale 不同時會改數值。若 C1 仍在 6.5 tok/s 附近，這個假設不成立。若 MoE 單獨仍低於 16.74，再只加 `--fp4-gemm-backend marlin` 做第二格。這不是 AX 的程式變更。

### 2. Decode CUDA graph replay：上游旗標

報告把 graph 關掉，是受控基線，不是 PP2 的硬限制。1.0.0 只對 PP 的 prefill graph 預設關閉；decode graph 仍可開。batch 1 與 4 都在預設捕獲清單裡，只要 `--cuda-graph-max-bs-decode` 至少為 4。四客戶端總吞吐是單客戶端的 5.3 倍，符合每 token 的 launch 成本被分攤。vLLM 本身也是 eager，所以 graph 解釋的是 SGLang 這條基線還能省多少，不是 vLLM 已經用 graph 贏過的那一段。

可證偽測試：只開 decode graph，prefill graph 維持 PP 預設關閉。日誌要看到 batch 1 與 4 的 capture，而且 replay 時 `can_run_cuda_graph` 為真。若捕獲失敗、退回 eager，速率仍約 6.5 / 34 tok/s，假設即不成立。權重已經各占約 65 GiB，兩台機器各有 122 GiB shared memory；這個測試同時確認捕獲後仍能完成 64 token，而不是只看有沒有 OOM。

Graph 與 overlap 會交互。proxy tensor 是 replay 靜態緩衝的 view；`can_run_cuda_graph` 為真時，下一次 forward 會等 NCCL 讀完才重播。只在 eager 上量 overlap，不能代表 graph 開啟後的行為。

### 3. PP 通訊 overlap：上游旗標，預期小於前兩項

`SGLANG_PP_COMM_OVERLAP` 預設關閉。打開後，PP tensor 的 send/recv 改走專用 stream，避免 async send 透過 scheduler stream 擋住下一次 forward。`pp_async_batch_depth` 則把 loop 加深成 `pp_size + depth`，讓最後一級把輸出先緩衝，用別的 microbatch 蓋住 CPU 後處理。

C1 只有一個請求，第二個 microbatch 是空的，async depth 不該改變 C1。階段之間傳的是 hidden state，不是權重；以目前約 155 ms/token 來看，10GbE 上那次小張量傳輸解釋不了與 vLLM 相差的約 95 ms。這項只適合解釋 C4 剩下的約 12%，或 graph 開啟後少掉的 fence。

可證偽測試：先在 eager 基線只設 `SGLANG_PP_COMM_OVERLAP=1`。C1 若上升超過幾個百分點，再在假設 2 的 graph 配置上重跑，確認 fence 仍在且沒有靜態緩衝被下一輪 replay 覆寫。接著只在 C4 把 async batch depth 設為 1。C1 必須維持原速率。PP2 有兩個 microbatch 時，偶數 rank 先送、奇數 rank 先收；兩邊都先送會在跨機 NCCL 上互等。`SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM` 不適用於這份工作負載：prefill chunk 是 512，而 prompt 最長 426，每一段都已是最後一個 chunk，decode 也不是 extend。

三項都是上游旗標。AX 的 QK 融合不在這三項裡。

## 2. QK 融合的正確性、形狀與 PP 不變量

TP1 的服務路徑是 `MiniMaxM2QKRMSNorm._forward_naive`：先 `contiguous()` 把 Q、K 各物化成一塊，再跑 sum-of-squares kernel，最後跑 normalize kernel。`qkv.split` 出來的 Q、K 是同一列上的 view，列 stride 是 `q_size + 2 * kv_size`，最後一維 stride 為 1。V 不做 norm。TP1 沒有 all-reduce，`tp_world` 為 1。

對照公式是這兩個 Triton kernel，不是 `MiniMaxM2RMSNormTP.forward`。後者用 `mean` 再 `rsqrt`，服務路徑不會呼叫它。每個 row 要各自用 FP32 做 `sum(x * x)`，再

`rsqrt(sum_sq / D / tp_world + eps)`，然後 `(fp32(x) * inv_rms * fp32(w)).to(x.dtype)`。

`eps` 是模組上的 `variance_epsilon`（建構預設 `1e-6`），不是 apply kernel 簽名裡的 `1e-5`。Q 與 K 的 reduction 必須分開，寬度通常不同。

現有 apply kernel 用輸入的列 stride 寫輸出。`_forward_naive` 之所以安全，是因為寫入前已經 `contiguous()`，輸入 stride 等於輸出的 `D`。融合 kernel 若直接讀 strided view、再寫新的 contiguous 輸出，必須用獨立的輸出 stride。沿用輸入 stride 會照 `q_size + 2 * kv_size` 去寫一塊只有 `D` 寬的緩衝。

建議的閘門與測試邊界：

- 只在 CUDA、`attn_tp_size == 1`、`q`/`k` 為二維、同一 batch、同一 device、`stride(-1) == 1` 時啟用。其他情況留在現有的 naive、CPU 或 TP>1 fused 路徑。
- `D` 維持現有的單 program、`next_power_of_2` 與 mask。mask 外的載入必須是 0，不能進 sum；權重 mask 的 `other=1` 也不能進 sum。Q 的寬度常常不是 2 的冪，K 常常是，兩種都要測。
- 參考張量是「先 contiguous，再跑現有兩個 kernel」的輸出，不是另一套 PyTorch mean。要比對 strided 輸入、非 1 的權重、真實 `eps`、BF16 啟動與權重，batch 至少含 1、4 與 prefill chunk 512。空 batch 在 `forward_prepare` 就返回，不應進 kernel。
- 回傳新的 contiguous Q、K，讓後面的 RoPE 沿用現在的契約。不要改走 in-place 的 `fused_tp_qknorm`，那條路徑會改寫輸入，而且依賴 TP all-reduce 的 workspace。
- CPU：`_world_size == 1` 時必須仍走 `fused_qk_rmsnorm_cpu`。測試要證明閘門打開時 CPU 路徑不變，GPU 閘門關閉時仍是原來的兩個 kernel。
- PP：norm 在各 stage 的本地層上完成，線上傳遞的 proxy tensor 仍是 hidden state。兩 rank 的單元測試應與單機呼叫一致，且這段沒有 collective。TP>1 若要做，必須先 all-reduce padded 的 sum-of-squares，再做 `rsqrt`；不能把 `/ tp_world` 折進本地 sum。
- 與 graph 一起開時，kernel 裡的配置必須能被 capture，而且 batch 1 與 4 的 replay 結果要與 eager 一致。不同 batch 的 bucket 不能共用一塊依 B 配置的緩衝。

接線方式沿用現有插件：`check_sglang` 鎖 1.0.0，在 `installation()` 裡用 `patch_attribute` 打到 `MiniMaxM2QKRMSNorm`，由設定旗標在 `_install_fixes` 決定是否安裝。失敗時 `PatchSet.rollback` 會撤銷。不要在 `register()` 裡無條件換掉。

## 3. 什麼樣的證據才夠出貨

上游旗標可以寫進這條 PP2 啟動建議，條件是同一工作負載、兩種開機順序都量過。第一次四客戶端 AX 比 stock 慢 7.9%，對調開機順序後只剩 0.7%，所以小於約 10% 的 C4 差距必須兩邊都看到。C1 若從約 6.5 升到 16.74 以上，這個順序效應蓋不住。

出貨門檻：

- 彙總後的 C1、C4 output tok/s 都高於 16.74 與 38.04。暖機後的兩次 pass 都要列出來，不能只報單次。
- C1 的 16/16 文字 digest 與目前 eager stock 一致。報告裡 C1 在兩種開機順序都是穩定的；C4 連 stock 自己都對不齊，不能拿來當品質證據。
- 同時報 C1/C4 的 median TTFT，以及 403–426 token 那一組。vLLM 的 C4 長 prompt TTFT 中位數是 2066 ms，stock 是 1051 ms。吞吐過線但首 token 變差，要單獨寫出來。
- Marlin 那一格要附上「scale 沒被折壞」的啟動日誌。digest 不一致就停，即使 tok/s 過線。
- Graph 那一格要附上 capture 與 replay 證據，以及捕獲後仍能跑完 64 token 的記憶體結果。

這樣仍未證明的部分：64 token 的合成 prompt 不是完整回答品質；報告已寫明這 160 筆沒有對完成的答案評分。也還沒有非 greedy、更長生成、其他 batch、FP8 KV、管理網路對照、單機、或 DFlash。SGLang 1.0.0 的一般 PP2 不支援 DFlash decode，不能把別的 drafter 或 TP 配置混進這張表。H3 與 TensorRT 兩列是相容性失敗，沒有速度。

QK 融合預設保持關閉。要開預設，除了上面的精確張量比對、CPU 接線測試與 GPU A/B，A/B 還必須疊在已經勝出的 Marlin / graph 配置上再量一次。Graph 若已經把現有兩個小 kernel 收進同一張圖，融合的 launch 收益會消失。即使 A/B 變快，它證明的也只是 C1 digest 與參考張量；TP>1、NPU 的 `split_qkv_tp_rmsnorm_rope`、抽樣解碼與完整答案品質仍未證明。
