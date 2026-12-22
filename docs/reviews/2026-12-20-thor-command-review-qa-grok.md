**建議：Ship。** `--width` 與 17 張 prefill 圖的啟動器接線沒有會改錯預設契約、或讓既有對照失效的必修缺陷。17 圖的重啟、完整作答、混合流量與長時驗證仍在進行，屬後續量測，不是啟動器錯誤。

### 必修
未發現。

### 已核對（量測）
- **選項優先序。** `benchmarks/sglang/run_qwen4_5090.sh` 第 30–47 行：`thor-throughput` 忽略繼承的 `QWEN4_TUNE_WIDTH`；僅 `4|8 --width 2..8` 覆寫。無參數時仍為四槽寬度 6、八槽寬度 4。`thor-deterministic` 第 68 行仍為 `${QWEN4_TUNE_WIDTH:-8}`。`ax-engine-sglang/tests/test_qwen4_optuna.py` 第 60–97、111–173 行覆蓋髒環境、拒絕項與混合選擇器寬度限制。
- **兩條契約連續。** 吞吐量仍釘 Triton 草稿、subset、non-atomic HC、短 QSA、bounded 圖、`AX_DFLASH_MIXED_GREEDY=0`。確定性仍為寬度 8、完整詞表、native HC/QSA。Tendem：`run_tendem_thor.sh` 第 40–61 行只在 chunked `deterministic` 於既有 13 檔前加 `2 4 8 16`；`throughput` 與 `deterministic-unchunked` 不變。`test_tendem.py` 第 113–139 行與此一致。
- **相等性。** 主表 2.06× 與 88 題 token 全對是確定性寬度 8。吞吐量 `--width 8` 為 11/88 對 target（`REPORT.md` 吞吐量寬度節）。兩者未混稱為同一契約。
- **EOS／計時。** `bench_thor_answers.py` 第 65、115–127 行：`ignore_eos=False`，warmup／idle 在計時外；分數與雜湊在牆鐘內（報告已寫）。容量端普通 EOS 用 serial＋兩次 fixed，不用忽略 EOS 的 stream（`check_thor_capacity.py` 第 257 行）。

### 後續（非阻擋）
- 17 圖目前只有單次、單請求片段 24/24；16 圖漏掉長度 1。並行剩餘 1 token、重啟與長時仍缺。
- `bench_thor_sustained.py` 第 23–29 行 `server_settings` 未記錄 prefill `bs`，13／17 圖的作答 JSON 看起來相同。補上 `cuda_graph_config.prefill.bs`。
- 八槽 `--width 8` 未重跑 context-limit occupancy（現有表是預設寬度 4）。
