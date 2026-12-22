## 比較設計審查（約 200 字）

**阻斷問題**
1. `bench_qwen4_dflash2.py` 只讀 `prompts[:32]`。索引 0–7 用於暖機，8–31 才計時（`MEASURED`，第 15 行）。所以 192 題集實際只會測 24 題。題目也要先轉成 `prepare()` 產生的 `ids` 清單，否則 `valid_prompt` 會拒收。
2. 寬度：`thor-deterministic` 預設寬度是 8。須明確設 `QWEN4_TUNE_WIDTH=4 AX_THOR_BF16_TILES=1`，再執行 `thor-deterministic triton 8`，並保存 stderr 的 `width=4` 行與 `/server_info`。
3. `--reference` 要求 pass 順序完全相同。若反轉 client 順序，跨啟動雜湊須離線比對。

**必要控制**
- 每組比較都在同一台 Thor 上做，用同一個 wheel，Triton 快取狀態也要相同。記錄時脈、溫度與就緒時間。
- 兩組指令還有 HC、short QSA、draft vocab 的差異。結論只能歸因於整條指令，不能歸因於 tile。
- `ignore_eos=True` 會強制產生 128 token。結果不能與 normal-EOS 的 192 題表直接互換：該表在 8 slot 時確定性寬度 4 為 218.85 tok/s，吞吐寬度 4 為 238.44 tok/s。

**決策規則（事先寫定）**
- 主指標是 C8 tok/s 的四對差值。四對同向且差距 >1%（主機間差異約 1%）才算勝出，否則視為平手。
- 平手時以 C1/C4 速率與 TTFT 決定。C8 的 p95 在 24 個樣本中就是第 23 個值，應改報中位數與每對範圍。
- 確定性組的四次啟動雜湊必須完全相同，不符就作廢。吞吐組的雜湊與驗證次數只作描述，不代表品質。
