# 共用單筆與多筆 DFlash2 建樹程式的檢查

請協助審查在兩台 Jetson AGX Thor 驗證中的改動。唯讀，限用檔案閱讀、搜尋工具。
請勿寫檔、連網、執行 shell 或測試、閱讀其他評審或啟動其他代理。

## 閱讀順序

1. `ax-engine-sglang/ax_engine_sglang/ax_lattice.py` 的 `LatticeBuilder`。先前版本取
   `lattice_logc`，傳給 `tree_ops.beam_tree`，再用 `tree_ops.tree_struct` 和子節點
   與兄弟的布林矩陣。單筆請求的根是 int64，舊版用 torch.cat 合併它和候選 token。
   新版呼叫 `ax_btree.build_trees`，固定一列，共用批次版本的搜尋與陣列產生。
2. 同目錄的 `tree_ops.py`、`ax_btree.py`、`fc1_branch64.py`。請逐項核對分數、
   同分排序、遮罩、分支數上限、沿主幹優先、型別、索引、CUDA Graph 與編譯路徑。
   查閱 `ax-engine-sglang/tests/test_btree.py` 的既有對照。假設 SGLang 1.0.0、
   Torch 2.14.1、selector 16、15 個位置、16/32/64 節點。
3. 同目錄的 `ax_gdn_verify_tiles.py`、`fc1_fused.py`、`defaults.py`、
   `ax_btree_kernels.py` 及 `benchmarks/sglang/bench_tree_finish.py`。
   樹的最後一道核心現有獨立的 `AX_GDN_TREE_FINISH` 開關，N32 且 B4–8 在測 BV128。
   檢查條件是否可能誤用，以及驗證方法有何盲點。

## 回覆格式

請用繁體中文，最多 750 字。先列可重現的阻擋問題或明確說明查無問題，列出程式位置、
最小修正和一個反例。另選一個風險最低且對單請求有潛力的具體加速點，
附能在兩台 Thor 驗證的測量方案、停止條件、精度驗收標準。不要把微基準當作端到端增益。
