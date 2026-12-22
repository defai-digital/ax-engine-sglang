先讀指定檔案與相關程式，再依你列的檢查項對照。

`device_capability` 不在 `defaults.py` 前段，接著讀 GPU 探測與 README 的 Thor 記憶體段落。

先修正。

`ax-engine-sglang/ax_engine_sglang/defaults.py:1284`、`auto.py:125`：Thor 上 `serve MODEL --ax-auto --device cuda:0` 時探測回傳 None，不加 `--mem-fraction-static 0.70`，沿用 0.83。SGLang 是否接受 `cuda:0` 未確認。

`auto.py:125`、`defaults.py:1287-1294`：未給 fraction、未給 `--sm` 時，`--ax-auto` 在 SGLang 啟動前 `import torch` 並查 CUDA。探測失敗同樣不加 0.70。fork 後 worker 是否失敗未確認。

`ax-engine-sglang/README.md:52` 與 `README.md:927-928`：Thor 上 bf16 27B `--ax-auto` 得到 0.70，Thor 設定寫 0.80。

`auto.py:125`：B200 上 `serve MODEL --ax-auto --sm 11.0` 會加上 0.70；`--sm` 仍傳給 serve。SGLang 是否拒收未確認。

`--mem-fraction-static 0.5` 與 `=0.5` 會保留（`auto.py:124`）。底線寫法未確認。
