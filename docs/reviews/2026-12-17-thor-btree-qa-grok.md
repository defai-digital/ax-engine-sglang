在你給的 SM110、Torch 2.14.1、Triton 3.8 比對範圍內，`ax_btree_search._expand` 與 `_tree` 的索引、平手順序、祖先位元、token 型別、beam 排序和 rank 與 `beam_tree_batched` 加上 `tree_arrays` 一致。兩次 `topk` 都走 PyTorch，所以平手順序相同；同深度再以 topk 位置排序。`N=32` 的位元是 `uint32` 左移，`(N-1).bit_length()` 次倍增蓋得住 15 層。卷積用非負的 `parent` 往上走，錨點自指，輸出欄位與參考實作相同。`retrieve_index` 仍是 `arange(bs * nodes)`，draft 緩衝區在圖內直接讀 sampler 的切片。

**可行動項目**

1. `BatchedLatticeBuilder.run` 只在捕獲前用 sampler 當下那一批做一次 `torch.equal`。緩衝區初始是零，或只有一筆 lattice。比對失敗會關掉融合；通過之後圖就固定，replay 不再核對。證偽：旗標打開，先用全零 lattice 建圖，再把 bench 的全 `-inf`、`round` 平手、`int32` candidate、`with_rank=True` 寫進同一塊緩衝區後 replay，與 `fused=False` 比較。最小修法：在 `check_search` 用私有複本跑這四種輸入，任一筆不同就維持 PyTorch，且不要寫回 sampler。

**想法。** 搜尋圖中位在 B4、32 節點從 666 µs 降到 373 µs。報告裡的約 96 ms 是四請求的 target graph，lattice 中位約 0.70 ms。再調 `num_warps` 不會改這一輪的大頭。

**後續。** 先做已排程的四次啟動、每輪 72 條新 prompt、fixed 與 streamed 配對，看接受長度與請求時間。這次微基準沒有涵蓋那次比較。

這組已測環境可以打開 `AX_BTREE_FUSED_BUILD` 做該次伺服器比較。閘門仍限制 SM110、batch 2–8、15×16、節點 16 或 32、無 `chain_first`、`lmax >= 15`。在那次配對結果出來之前，不應改成自動預設開啟。
