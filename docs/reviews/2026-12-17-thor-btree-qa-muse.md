結論：維持預設關閉，不在量測組合自動開啟，等四啟動配對比較。

已核對索引、遮罩、tie順序、排序束索引與rank，與參考一致。僅本地讀檔，未執行測試或GPU。

1. Bug：[ax_btree_search.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree_search.py#L27) 的 `_tree`。`(1<<u).to(uint32)`在N=32時`1<<31`先有號溢位。重現：N=32深鏈，比對fused與`tree_arrays`的anc col31與depth。修正：先轉uint32再位移。
2. Bug：[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L102) 的 `_verify_batched`。int32 cand時batched tokens為int32，單路轉long。重現：int32跑`build_trees`看dtype；偽造：確認`EagleVerifyInput`接受int32。修正：`tree.long().flatten()`。
3. 想法：[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py#L133) 的 `can_fuse_search`。缺batch stride，`expand`使stride0=0仍通過。重現：expand logc比對fused與參考。修正：要求`stride(1)==256`且`stride(0)>=3584`。

後續：依提供數字，搜尋省約0.3ms，主圖約96ms；先跑72提示固定與串流配對，比tok/s、TTFT、exact IDs與verify counts再決定。
