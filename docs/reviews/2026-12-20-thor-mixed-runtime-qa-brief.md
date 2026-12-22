# Thor 混合解碼實作獨立 QA

請只讀本工作樹，以繁體中文作答。只讀下列版本控制中的程式碼、未追蹤的新檔案、測試與報告。
請勿改檔、啟動伺服器、執行測試、操作遠端主機、讀取家目錄、連外或再委派其他代理。
不必審查與此功能無關的歷史實驗。其他審查者會獨立作答。

## 待驗證行為

Qwen4-35B-A3B NVFP4 + DFlash2 的 day-0 環境使用 block verification。
在另一台 Thor 上，SGLang 1.0.0 的 Qwen3.8-27B NVFP4 與混合 NVFP4 Tendem
草稿模型，現在可選用 `serve 8 mixed` 或 `serve 4 mixed`。
此設定固定使用寬度八的原生 DFlash2 chain 和 GDN replay，並套用相同的
`AX_DFLASH_MIXED_GREEDY` wrapper。原本的樹狀吞吐設定與確定性設定仍保留。

第一對八槽實測中，固定混合批次的 greedy 完整序列從 167/192 提升至 192/192，
但隨後三種純採樣各 24 題的雜湊配對一致數為 0/72。每題指定 sampling_seed。
裝置層使用相同輸入和 RNG 狀態時，抽樣列的結果與狀態檢查都通過。
兩個 runtime 的 accept_sampling 都會呼叫 torch.rand。我們正以全新伺服器、
相同歷史、重複輸入及多送一批先行請求作對照，並測試跨 chunk、grammar、
logprob 與長時間輪替。這些進行中的測試請勿視作已通過。

## 閱讀順序

1. `benchmarks/sglang/run_tendem_thor.sh`、`benchmarks/sglang/run_qwen4_5090.sh`。
2. `ax-engine-sglang/ax_engine_sglang/` 的 `config.py`、`compat.py`、`defaults.py`、
   `doctor.py`、`plugin.py`、`tendem.py`、`ax_dflash_mixed.py` 中對應的分支。
3. `ax-engine-sglang/tests/gpu_dflash_mixed.py` 和 `test_dflash_mixed.py`、`test_tendem_mixed.py`。
4. `benchmarks/sglang/check_tendem_mixed.py`、`check_qwen4_mixed.py`、
   `check_stream_reuse.py`，以及 `bench_thor_sustained.py` 內的 `is_tendem_chain`。
5. `results/thor_nvfp4_hotpath/REPORT.md` 的 Tendem with sampled peers、Tendem with a fixed chain、
   Installed selector on the GPU、Mixed verification on the installed server。
   `docs/reports/data/2026-12-17-thor-nvfp4/` 的 `validation.json` 和
   `tendem-mixed-release.json` 可按需抽查。後者在本輪審查開始時僅含首對資料。

## 回答格式

- 先列需阻擋合併的具體問題。請附相對路徑與函式名或行號、重現條件、可觀察影響及最小修正。
  沒有請明說。請區分已證實與需查證的風險，勿猜測本地沒有的上游實作。
- 接著審查量測是否能區分同一次 selector 呼叫、伺服器的 RNG 歷史、路由切換和目標模型一致性。
  列出最重要的缺失對照及合併條件。若主張效能回歸，請說明對應的可比負載。
- 最後列出可延後改善及接受或不接受這個選用設定的理由。
- 請控制在 900 個中文字內。省略工具執行紀錄、外部連結及絕對路徑。
