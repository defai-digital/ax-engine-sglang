• 我會依指定順序核對兩套 kernel 的索引、檢查點與提交語義，再區分可證明事實與需實測的效能判斷。

• 兩套路徑的差異已確認：batched kernel 多了 request 維、flat-to-local 節點轉換與負 slot 的提前返回；下一步檢查現有測試是否真正覆蓋逐位狀態與 track 寫入次序。

• **建議先試純 grid 重排，不改 32×32 tile。** 在 `fc1_fused.py:102-108`、`ax_btree_kernels.py:155-164` 將 `lh` 放到最慢維，`(q/bq, ik)` 展平到最快維且 `ik` 內層；啟動處為 `fc1_fused.py:278,296`、`ax_btree_kernels.py:188-199`。每個 program 仍處理相同 `[ik:32, iv:32]`，可能改善同一 head 的 64 KiB 狀態區域之 DRAM/L2 局部性。這是最易驗證且最可能有效的實驗，但效能推測須實測；另設開關，勿重用僅控制最後投影的 `AX_GDN_TREE_FINISH`（`defaults.py:1072-1076`、`README.md:404-415`）。

  **程式可證明的事實／不可改條件**

  - 純 grid 雙射不改每 tile 的運算元或跨 program 歸約；必須保留 `t=32`、`tl.dot(..., input_precision='tf32x3')`、warps 及寫入公式。`BS<=16` 已由 `-1` padding、mask 和零 K/V 處理；改成 16-wide dot 會改變 TF32x3 歸約形狀，不能保證逐位相等。兩處 `spec_steps`（`fc1_branch64.py:144,224`）也不是寫回調參點。
  - batched 路徑使用 `Ends[which*B+b]`、`Path+b*PS`、`flat-b*NN` 及 `(l*KM+b)*GH+h`，並對負 `u/slot/dst` 提前返回（`ax_btree_kernels.py:164-185`），這些防線不可刪。單筆 kernel 只以 `u>=0` 遮罩 store；若 `u>=0` 而 slot/dst 為負，仍會負位址讀寫，不可拿它處理 padded row。
  - `AX_SSM_POSITIONS` 下 `S` 與 `Out` in-place。track checkpoint 必須先於 accepted state（`fc1_fused.py:245-252,273-278`）；不可合併或反轉兩次 launch，否則 track 可能讀到已覆寫的舊狀態。conv、空 accept、取消與原生 commit fallback 亦應保持。

  **最小檢查與採用條件**

  以舊 kernel 為 reference，而非同時修改兩套後互比。覆蓋 B=1/2/8、N=16/32、BS=1/15/16、負 path/ends、有效 `u` 搭配負 `InterSlot` 或 `track_slot`、非連續 slots、capacity>B、track≠last 及 in-place sentinel；全部輸出、狀態和未寫區域用 `uint8` 比較。現有 snapshot 檢查是浮點 `torch.equal`（`gpu_btree_kernels.py:31-35`），且缺負 track-slot 案例；`bench_tree_finish.py` 完全不涵蓋 commit。

  先量 snapshot 佔整輪比例，再量 B/2B ends、cap/non-cap、track 開關的 kernel 與端到端時間。若 grid 重排無穩定收益或 snapshot 佔比可忽略，就不改預設。
