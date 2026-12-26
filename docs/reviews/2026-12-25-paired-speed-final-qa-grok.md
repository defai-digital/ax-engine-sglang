先讀相關 skill 與目前 worktree diff，再核對這次 paired-speed 的修正與回歸測試。

接下來會讀完整的 `paired_speed.py`、相關測試與選取邏輯，確認修正涵蓋拒絕與接受兩種篩選情況。

邏輯看起來有套用篩選、要求非空且兩邊鍵集合一致。接著會跑回歸測試，並實際驗證拒絕與接受的篩選案例。

PASS

修正已堵住原本只走交集的漏洞。`benchmarks/sglang/paired_speed.py` 現在先套用 `--sets` / `--conc`，要求選取結果非空，並要求兩邊覆蓋同一組選取後的 `(prompt_set, concurrency)`。原先部分重疊或完全不相交的工作負載會印出空表或部分表格後以成功結束；現在會以 `SystemExit` 拒絕。表頭也改到覆蓋檢查之後才輸出。

回歸測試 `BenchmarkToolTests::test_paired_speed_rejects_different_workload_coverage` 通過。左檔多一個 `math` 時，未加過濾會拒絕；`--sets chat` 因選取為空而拒絕；`--sets code` 在未選取覆蓋不同時仍成功。`test_paired_speed_rejects_different_ordered_prompts` 與完整 `test_benchmark_tools.py`（41 tests）也通過。

額外核對過的拒絕案例包括：完全不相交、左右對調多出來的鍵、concurrency 不一致、`--conc` 選到只有單邊存在的點，以及兩邊都沒有結果。接受案例包括：相同覆蓋、`--sets code`、`--conc 1`、`--sets code --conc 1`，以及真實 `speed_greedy.json` 配對在無過濾、`--sets code`、`--conc 1`、`--sets chat --conc 1` 下的輸出。選取後的 digest 檢查仍只作用於入選鍵。周邊的 `points()`、digest、請求筆數與比率計算沒有因此出現新的可達正確性問題。
