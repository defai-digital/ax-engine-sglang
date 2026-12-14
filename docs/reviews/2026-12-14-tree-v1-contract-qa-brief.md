# SGLang 1.0.0 樹驗證的排程與長度契約

請獨立做唯讀評審，限讀下列檔案。不修改檔案、不使用 shell、不執行測試、不連線，
不讀取其他評審，也不啟動代理。找出實際能觸發的錯誤。請勿假設所有 CPU 長度鏡像
都可靠，或所有鏡像都過期。

## 閱讀順序

1. 先讀 SGLang 1.0.0 的上游程式碼。離線副本在
   `results/sglang_v1_tree_thor_2026-12-14/raw/upstream/`，只保留檔名。
   依序看 `dflash_info_v2.py` 126–218、`scheduler.py` 5275–5315 和 5385–5490、
   `overlap_utils.py` 687–745、`dflash_worker_v2.py` 3930–4140、
   `runner_ids.py` 458–545、`triton_backend.py` 819–838 和 1170–1200。
   必要時查 `iteration_ids.py` 或 `eagle_worker_common.py`。這些是安裝套件中的
   原始檔，未納入 Git。若無法存取其中某份，明確說明證據缺口。
2. 讀 `ax-engine-sglang/ax_engine_sglang/` 的 `worker_gen.py`、
   `fc1_branch64.py`、`ax_fast.py`、`ax_btree.py`，以及
   `ax-engine-sglang/tests/test_branch_state.py`。特別檢查上游會何時更新
   CPU 長度、上界何時合法、例外後恢復的欄位、已接受路徑的位置。
3. 看 `benchmarks/sglang/bench_27b_nvfp4.py` 和 `compare_27b_runs.py`，
   檢查兩次測量能否誤比不同的分組方式，或不慎誇大加速。固定組走批次 API，
   連續送件以完成一筆再補一筆的方式運作。兩者分開統計。

## 回覆格式

用繁體中文，最多 700 字。先給建議，再列最多三個可驗證的問題。每項指出相對路徑
和行號、可達條件、可觀察的錯誤、最小修正與驗證方式。分清已證實與推測。若查無
具體錯誤，列出最值得補測的一種情況即可。不要推估其他硬體的性能。
