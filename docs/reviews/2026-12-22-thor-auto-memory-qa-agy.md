**判決：先修正（Fix first）**

1. **使用者設定被覆蓋**（[auto.py:124](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L124)）：輸入 `MODEL --ax-auto --mem-fract 0.5` 時，`token.startswith("--mem-fraction")` 無法識別縮寫，仍會附加 `--mem-fraction-static 0.70` 覆蓋使用者設定。
2. **`serve` 與 `doctor` 不一致**（[auto.py:125](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L125)、[cli.py:26,39](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/cli.py#L26-L39)）：輸入 `serve MODEL --ax-auto --sm 11.0`，`expand` 透過 `doctor.parse` 接受 `--sm 11.0` 並加上 `--mem-fraction-static 0.70`，但未移除 `--sm`；`doctor` 可執行，而 `serve` 會將未知旗標傳給 SGLang 導致失敗。
3. **啟動前探測 GPU 風險**（[cli.py:26](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/cli.py#L26)、[defaults.py:1292](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/defaults.py#L1292)）：在 SGLang 啟動前呼叫 `torch.cuda.get_device_capability`，可能在父程序初始化 CUDA context，於 Thor 統一記憶體佔用資源並影響後續程序。
4. **文件與程式不符**（[README.md:926-927](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/README.md#L926-L927)、[auto.py:124-126](file:///Volumes/Ext16TR0/code/ax-engine-sglang/ax-engine-sglang/ax_engine_sglang/auto.py#L124-L126)）：文件指出 27B bf16 應設 `0.80`、NVFP4 需搭配 `--chunked-prefill-size 2048`，但程式對 27B bf16 亦設 `0.70` 且未加 chunked prefill。

**未確認項目**：未執行測試或伺服器；未實測 PyTorch `get_device_capability` 是否建立 CUDA context，以及 SGLang 對 `--mem-fract` 之接受度。
