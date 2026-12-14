**兩項殘餘風險與推翻觀察**

1. **動態退場觸發實作缺陷**：10 題固定 8 筆無退場；`math-0012` 第 134 token 分歧，恐源自 `bs` 縮減或模式切換的狀態/索引錯位（`fc1_branch64.py` `_tree_bound`、`fc1_fused.py` `POS` 原地寫入或 `ax_btree_kernels.py` 填充列），壓測未覆蓋此時序。
   - *推翻*：`bs=1` 或固定 `bs=8` 仍分歧；或舊版改列序即錯。

2. **算子與浮點歸約差異**：`ax_gdn_verify_tiles.py` 依 `bs>=4`/`<=3` 切換 `BV=128/64`，`RING_BLOCK_V=16` 改 FP32 歸約順序，加 `tf32x3` 可翻轉臨界輸出；`compare_27b_restarts.py` 未鎖定每輪 `bs` 與 tile。
   - *推翻*：鎖定 `bs`、成員與 tile 後仍分歧，或 logits 差遠超舍入量級。

**Thor 下一步**

第 3 組受控重播：
- **控制變數**：固定該組、列序與 seed 42，分測 `bs=1`、固定 `bs=8` 及重現退場批次，記每輪 `bs` 與第 134 token 前後 logits 差。
- **停用時機**：固定排程仍分歧或誤差超舍入量級時，依序停用 `AX_GDN_VERIFY_TILES`（含 finish/snapshot tile）、`ax_state_cap.POS`、`AX_BTREE` 與無鏡像 `bound`，開 `ax_fast.CHECK` 對照原生 GDN。
