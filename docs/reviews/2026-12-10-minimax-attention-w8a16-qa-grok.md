我先依指定順序讀報告、探針與掛載補丁，只做靜態審查，不改檔、不連主機、不跑程式。

這個試驗可以上機做可選的 A/B，但不能當預設，也不能寫成與 BF16 權重等價。它只改 MiniMax 兩個 attention 投影、且只在 1–8 列；BF16 參數必須原樣留下。掛載補丁目前做不到「關掉就等於沒掛」：模組一載入就替換 `quant_method`，量化實作還在 diff 外面。

## 算術範圍

範圍只應包含 TP1、SM 11.0 上這兩個已載入的 BF16 矩陣：融合 QKV `(8192, 3072)` 與 O `(3072, 6144)`。檢查點裡的 FP32 只解釋來源；伺服器先收成 BF16，探針也是對那份 BF16 做 `F.linear`。打包必須沿用探針的 group-64 對稱 INT8：群組沿 K、scale 為 `amax/127` 的 BF16、整數範圍 `[-127, 127]` 再加 128、`uint8b128`、空的 `perm`（沒有 act-order）、`use_fp32_reduce=True`、`use_atomic_add=False`、無 bias。

NVFP4 MoE、BF16 KV、QK RMSNorm、RoPE、attention、sampling 與 PP2 都不在這個選項裡。M>8（含 512-token prefill chunk）應走原來的 BF16 GEMM。Decode graph 桶是 1、2、4，自回歸時落在 Marlin 分支；兩個 arm 都應是自回歸，否則 verify 寬度會把列數乘上去。

探針只證明了 kernel 層的事。六層真實權重、合成列、group 64：單列 QKV 由 210.93 / 211.09 µs 降到 104.46 / 105.21 µs，O 由 156.40 / 155.49 µs 降到 83.14 / 83.27 µs；1、2、4、8 列的降幅大約維持在 46–51%。相對 BF16 的 L2 最大約 0.74%。Group 128 與 per-channel 有時更快，但投影誤差更大。CUDA graph 對上的是同一條 Marlin eager 路徑，不是 BF16 的逐 bit 結果。0.74% 是高斯輸入上單次 GEMM 的誤差；Q/K 誤差會再經過 softmax，62 層殘差會累積，這個數字不能外推成服務品質。

`w8a16-attention.diff` 沒有把這套打包寫死。它呼叫容器裡的 `ax_probe_m27_attention_int8.q8_pack` / `marlin`，而探針函式叫 `pack_attention_weight` 與 `apply_attention_weight`。上機前要對到同一支 `gptq_marlin_gemm` 與 `use_fp32_reduce=True`。輸出 dtype 也要確認是 BF16；探針把兩邊轉成 float 再比，沒有鎖 dtype。

## 權重所有權

`process_weights_after_loading` 先呼叫原本的 BF16 後處理，再從 `layer.weight` 衍生 INT8。BF16 `Parameter` 要繼續給 fallback 用，打包不能就地改它。INT8 權重與 scale 是第二份副本，掛在 `layer._ax_group_weights`，不是 parameter / buffer，也不會進 `state_dict` 或 offload。這台伺服器是載入一次就留在 GPU 上，這樣可以；之後若替換 `layer.weight`，副本會過期。

記憶體是疊加的，不是取代。每個 rank 上全部 attention 層都會打包，不只探針那六層（1、11、23、34、47、59）。QKV 的 BF16 約 48 MB、INT8 約 24 MB；O 約 36 MB 與 18 MB。31 層大約再多 1.3 GB。Thor 上要先確認 KV 與 NVFP4 專家之外還有這段空間。

## CUDA graph 下的 workspace

探針讓六層、三種 group、兩種投影共用一個 `marlin_make_workspace`，graph 裡依序重放，而且對得上 eager。這只說明這顆 kernel 在這些 shape 上會在結束時把 lock workspace 清回可重用狀態，串行重放是安全的。

補丁改成每個投影模組各一份 workspace，並在載入權重時分配，地址在 capture 之前就固定，這比在 `apply` 裡分配正確。自回歸 PP2、每個 rank 同時只有一個 compute forward 時，這樣足夠；NCCL 不用這塊 workspace。同一層若有兩個 compute forward 疊在不同 stream（async batch depth > 0，或第二條 stream 再打 Marlin），共用 lock 會互搶。這次 A/B 應維持 depth 0，並寫明原生 PP overlap 只重疊通訊與計算。

`use_fp32_reduce=True` 還需要一塊依 M 與 SM 數配置的 FP32 scratch。高階 wrapper 若每次 `c=None` 現配，capture 可以錄進 graph pool，但每個 batch 桶必須有自己的 graph，不能用 M=4 的 graph 重放別的列數。不要在 replay 路徑上對 lock workspace 做 graph 外的 `zero_()`。

`x.contiguous()` 在已是連續張量時是空操作；decode 的靜態 buffer 通常已連續。若 capture 時遇到非連續張量，這次分配會被烤進 graph。小列分支應要求 `x.is_contiguous()` 且 `x.shape[1]` 等於 K，否則改走 `super().apply`。

## 保留原生 fallback

原生路徑是：選項預設關閉時，`qkv_proj` 與 `o_proj` 仍是原來的 `UnquantizedLinearMethod` 物件，頂層也不要 import 探針模組。開啟後只在同時滿足這些條件時走 Marlin：bias 為空、二維、BF16、CUDA、M 為 1–8、K 與載入時一致、權重 shape 為上述兩個、SM 11.0。其餘呼叫 `super().apply(layer, x, bias)`，且 BF16 權重內容不變。

現在的補丁在 `MiniMaxM2Attention.__init__` 無條件換掉 `quant_method`。shape、dtype 或裝置不符會直接 `RuntimeError`，整台伺服器起不來，而不是退回 BF16。對照組必須使用沒掛上這份 diff 的容器。M>8 的 `super().apply` 本身是對的，而且 prefill CUDA graph 在這套設定裡是關的，512 列不會被烤成 Marlin。

有一個會讓試驗空轉的缺口：有 bias、三維輸入或 dtype 不符時，路徑會靜默退回 BF16，但權重已經打包。Capture 時應看到每個投影 shape 各一筆「small-row」log；沒有這筆記錄就不能把該次吞吐算進 W8A16。

## 若服務變快，最有用的準確度閘門

八題與六題長答案會漏掉這種誤差。先前同鏈路的 C4 文本摘要就已經分叉，客觀題仍是 8/8。再量一次合成輸入的 L2 也加分有限。

應做的是：**與 BF16 arm 對齊 token 的 teacher-forced logprob**。同一段真實 prompt、同一條 token 序列，分兩段記：prefill 位置（兩邊投影都應是 BF16）與 decode 位置（試驗臂的 QKV/O 才是 group-64）。報告每個位置的 |Δlog p| 中位數與尾端、argmax 改變的比例，以及 greedy 解碼第一次分歧的位置。序列要長過吞吐測試的 64 token，讓殘差累積露出來。Prefill 位置若已分歧，代表兩邊根本不是同一個對照；只有 decode 位置分歧，才是這條混合路徑的誤差。不完整答案要計數，不能拿掉。

## 要有哪些證據才可選出貨

- 預設關閉的執行期選項；文件寫明混合精度，並寫明與未改權重的 BF16 不是逐 bit 等價。
- 同鏈路、低 RX、PP2、自回歸、兩邊都用 decode graph（1/2/4）且 log 為 replay。C1/C2/C4 的吞吐與 TTFT 都報，並附上 QSFP socket 證據。C4 在既有重開機裡可以從大約 38 到 43 tok/s 晃動，小幅度領先不能單獨當勝出。
- 上述 logprob 閘門兩邊 rank 都做。八題客觀題（含 EOS）與六題完整回答用同一套 sampling；截斷次數分開報。
- 打包實作與探針 group-64 路徑一致，輸出為 BF16；M=8 走 Marlin、M=9 走原生 BF16，且 M=9 與未掛補丁的 GEMM 一致。
- 每個 arm 一次開機的完整紀錄，含選項實際觸發的 log，以及多出來的 INT8 權重沒有把 KV 預算擠掉。
