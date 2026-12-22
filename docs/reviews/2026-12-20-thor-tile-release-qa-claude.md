**Verdict：** Qwen4 只在 `thor-deterministic` 啟動器內預設開啟，plugin 本身不自動開啟。Tendem 從服務路徑移除，只保留可重現的實驗。

**Qwen4（`AX_THOR_BF16_TILES`）：建議在 `run_qwen4_5090.sh thor-deterministic` 內預設開啟，plugin 保持 opt-in**
- **決定性證據：** 主配對系列共 16 對 32 次啟動，12 格串流和 8 格完成時間都是 4/4 勝。增益在 C1 約 +8.5%，在 8/8 是 +1.5% 至 +1.7%，臂內變異係數 ≤0.31%。2,816 個數值答案和 1,152 條串流全部相同，驗證次數也一致，並與只用 target 的參考輸出相符。伺服器內並排比對 7.78G 個 BF16 word 全部相同，離線比對 850M 個 word 也全部相同。另外，單對的早期試驗已排除在主系列外。
- 不建議 plugin 全域自動開啟。`install()` 和 `_check_backend()` 遇到版本或原始碼雜湊不符時會直接 `raise`。若自動開啟，任何 torch、Triton 或 SGLang 漂移都會變成啟動失敗。

**Tendem（`AX_TENDEM_BF16_TILES`）：建議移除**
- **決定性證據：** 8 槽 refill 和 8 客戶端串流在每一對都較慢，refill −0.39%（0/4 勝），8 客戶端 −0.36%（0/4 勝）。原本 7.73 ms 中已有 7.65 ms 與 CUTLASS 重疊，而 joint span 反而增加 0.88 ms。
- **最小保留方式：**
  - 先提交目前未追蹤的 `ax_thor_bf16.py` 和 `gpu_thor_bf16.py`，並為這個 commit 打 tag。
  - 之後刪除伺服器路徑：`_plan_thor_bf16_tiles` 的 tendem 分支、`defaults.py:1269`、config/compat/doctor 的旗標，以及啟動器的 `case`。
  - 保留 `tendem_tiles()` 和 `gpu_thor_bf16.py --tendem`，作為只做 kernel 對照的工具。
- **可能翻案的閘門：** profile 顯示暴露的 BF16 時間（BF16 減去 intersection）在 C8 超過約 1 ms，且 target 起始間隔縮短 ≥1%。例如更換 FP4 GEMM 後端或移除重疊的串流時，就可能出現這種情況。

**問題與測試**
1. 我在 checkout 中找不到伺服器並排比對診斷的程式碼。它目前無法重現，應該納入版本控制。
2. `run_qwen4_5090.sh:90` 允許 `AX_DFLASH_MIXED_GREEDY=1` 與 tiles 同時使用，但配對系列沒有測過這個組合。要嘛封鎖，要嘛補測。
3. `test_qwen4_optuna.py` 只測 opt-in。改成預設開啟後，需要補測試確認預設值會解析成 `1`、`thor-throughput` 仍然拒絕，以及設 `0` 能退回原本的 kernel。

**切換後的發布重測**
1. 在安裝好的 wheel 上用新的 seed 跑 `gpu_thor_bf16.py`。
2. 確認啟動日志顯示 `selected qwen4_tiles`，且解析後的環境與 enabled 臂相同。
3. 至少再做一次 4/4 和 8/8 的開關配對，其中包含 88 題正常 EOS 的 digest 比對、對 target-only 參考的比對，以及 `--verify-counts`。

**殘餘風險：** 位元一致性只證明了在已測輸入和固定版本組合（PyTorch 2.14.1、Triton 3.8.0、day-0 SGLang）下成立。16/32 列的 tile 改走 `mma.sync`，不是原本的 `tcgen05.mma`，所以在 8,192-token 等未測形狀或升級後，捨入是否相同並沒有證明。另外 8/8 的啟動就緒時間多了約 3 s，8 客戶端的 p95 TTFT 範圍也變寬。
