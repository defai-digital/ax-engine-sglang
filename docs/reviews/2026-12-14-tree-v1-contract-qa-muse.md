建議：生產停用 overlap 鏡像重用；比較沿用 `fixed_groups` 標記，已阻擋混比；補測連續批次中新請求併入。

1.[推測] [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py):58-62 重用 `old_host`。已證實測試可注入 stale（[test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py):275-286）；上游承認 `fi` 與現行 indices 待統一（`overlap_utils.py`:741-742）。可達：overlap 且 future 非空，併入或過濾後 indices 變動。錯誤：mask 以錯長排版，注意力錯，輸出變。修正：刪重用，一律 `prefix` readback。驗證：`AX_CHECK=1` 跑併入負載，看是否報 `mirror differs`；修正後輸出一致。

2.[推測] [fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py):70-73 與 [ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py):189-212，reservation 下界僅 `CHECK` 驗。已證實 `CHECK` 抓單行過短（[test_branch_state.py](../../ax-engine-sglang/tests/test_branch_state.py):178-185）。可達：單行 bound 錯位過短，總量仍大。錯誤：該行 mask 尾截斷，驗證錯。修正：mask 尺寸改用 exact host，reservation 僅給 page-table。驗證：構造單行過短 bound，比對 `tree_mask_reference`。

3.[已證實無誤] [compare_27b_runs.py](../../benchmarks/sglang/compare_27b_runs.py):59-61 要求 `fixed_groups` 全等，46-47 分開統計，故不誤比、不誇大。驗證：互換目錄應報 `mismatched`。
