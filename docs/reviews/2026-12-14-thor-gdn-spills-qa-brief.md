# Thor 32 節點 GDN 暫存器使用評審

唯讀評審。只能閱讀下列檔案，請勿寫檔、執行程式或測試、啟動服務、瀏覽網路、讀取環境或呼叫其他代理。直接輸出繁體中文評審結果。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py` 的 `_prepare`、`_finish` 和 `tree_gdn`。
2. `ax-engine-sglang/ax_engine_sglang/ax_gdn_verify_tiles.py` 的 `tree_finish_launch`。
3. `ax-engine-sglang/ax_engine_sglang/fc1_fused.py` 的批次呼叫、`aux` 和持久狀態用途。
4. `benchmarks/sglang/bench_tree_finish.py` 和 `docs/decisions/2026-12-14-tree-verification.md`。

## 量測背景與待驗證想法

Triton 3.8.0、SM110、SGLang 1.0.0。32 節點、4 到 8 筆請求的生產 CUDA graph 在 `_finish` 使用 BV=128、4 warps。實際載入的 cubin 有 255 個暫存器、112 bytes stack、28 個 LDL 與 22 個 STL 靜態指令。相同節點數但 BV=64、4 warps 的版本沒有 LDL/STL。在已量過的完整樹驗證中，較寬的 tile 較快。4 筆請求時，48 層 `_finish` 共佔目標驗證 graph 內 GPU 核心合計時間 4.6%。這些都不能單獨證明 spill 是瓶頸。

考慮調整載入順序、提早計算 Pq、把 Pq 及 q 乘 eG 移至準備階段，或同時投影 Wk 和 q 以減少 S0 存活時間。必須維持既有 tl.dot 精度、累積順序，保留鍵、值、增益和所有輸出位元，並保留其他硬體與形狀的原始路徑。評估每個改法需要多少額外記憶體存取。暫時只做離線探測。

## 回答格式

以 350 至 600 個中文字列出以下三項。每項指出檔案和函式。

1. 你建議最先實測的一種具體變更、可能改善和代價。
2. 最容易造成數值或併發錯誤的細節，以及一個能抓到錯誤的測例。
3. 採納或停止的條件。請指出哪個建議應直接排除，以及原因。
