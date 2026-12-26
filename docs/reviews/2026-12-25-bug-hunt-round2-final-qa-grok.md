這是最終第二輪、只讀的缺陷修復驗證。我會先讀取相關技能與目前 worktree diff，再核對兩個修復、回歸測試，以及周邊可到達的正確性邏輯。

diff 已鎖定兩個修復。接著會讀完整實作與測試，並對短前綴、等寬前綴、長前綴以及 paired-speed 篩選逐項驗證。

PASS

兩個修正都成立，目前沒有確認到新的可達正確性缺陷。

**修正 1：paired-speed 工作負載覆蓋**

`benchmarks/sglang/paired_speed.py` 現在先套用 `--sets` / `--conc`，再要求選取非空，且兩邊覆蓋同一組 `(prompt_set, concurrency)`。無過濾的部分重疊、完全不相交、左右對調多鍵、`--conc` 選到單邊點、空結果，以及 `--sets chat` 的空選取，都會以 `SystemExit` 拒絕。相同覆蓋，以及 `--sets code`、`--conc 1`、`--sets code --conc 1` 的共同子集，仍可成功比較。選取後的 digest 檢查只作用於入選鍵。回歸測試 `BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage` 通過。

**修正 2：短前綴 verification pages**

`ax-engine-sglang/ax_engine_sglang/ax_verify_attention.py` 在 `mask is None` 時改用 `visible.sum(dim=1)`。`branch_pages(torch.tensor([10]), [0, 1], 8, None)` 得到 `indptr=[0,0,0,0,0,0,0,0,1]`、`pages=[10]`。回歸測試 `VerifyPagesTests::test_short_prefix_with_dummy_causal_mask` 通過。

短前綴、等寬前綴、長前綴都符合 dummy causal 可見長度：等寬 `size=4,width=4` 為 `[0,1,3,6,10]`；長前綴 `size=6,width=4` 為 `[0,3,7,12,18]`；既有 `size>=width` 案例仍輸出 `[0,2,5,8,12]` 與原本的 page 序列。`size` 從 0 到 11、`width` 從 1 到 9 的 108 組都與可見 page 數一致，`indptr` 非負且單調，末值等於 `pages` 長度；`size>=width` 時長度與修正前公式相同。有 live mask 的短前綴也得到同一組結果。`setup` 仍在 capture 時傳 `None`，周邊 `plan` 使用的 `indptr`/`pages` 邊界沒有新的長度不一致。

本次核對過：插件 CPU 套件 957 tests OK（16 skips）、`test_benchmark_tools.py` 41 tests OK、`test_paired_ci.py` 通過、engine contract schema 通過、`compileall` 與 `git diff --check` 通過。此環境沒有 NVIDIA runtime，`branch_pages` 與 wrapper 邊界只在 CPU mock 上檢查。
