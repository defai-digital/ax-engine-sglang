### 裁決

- **Qwen4 (`AX_THOR_BF16_TILES` / `qwen4_tiles`)：維持預設關閉（Off by default）**
  在主配對實驗（32 次啟動）中，所有負載均為 4/4 勝出：串流提升 +1.74%（8/8 C8：190.46→193.77 tok/s）至 +8.47%（4/4 C1：56.38→61.16 tok/s），88 題數值測試固定組 +3.90%～+6.72%、連續補充 +1.49%～+4.62%，且 2,816 份數值答案與 1,152 筆串流序列完全一致（見 [REPORT.md](../../results/thor_nvfp4_hotpath/REPORT.md) 與 [thor-tiles-http.json](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tiles-http.json)）。但考量其強綁定特定版本與低併發收益較大、高併發（C8 W8 僅 +1.49%～+1.74%）較小，不宜預設自動開啟，應保留為顯式選項。

- **Tendem (`AX_TENDEM_BF16_TILES` / `tendem_tiles`)：移除服務選項（Removed）**
  儘管微基準測試中位數加速 21.93%，主配對實驗中 8-slot C8 串流反而下降 −0.36%（264.47→263.52 tok/s，0/4 勝），連續補充 −0.39%（0/4 勝），4-slot 最大僅 +0.22%（誤差範圍內）。不值得承擔跨模組的維護成本。

### 最小可重現保留方案

從 [plugin.py](../../ax-engine-sglang/ax_engine_sglang/plugin.py)（`register`、`_install_fixes`）、[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py)（`_plan_thor_bf16_tiles`、`_check_tendem_tile_pairing`、`resolve`）及 [run_tendem_thor.sh](../../benchmarks/sglang/run_tendem_thor.sh) 移除 `AX_TENDEM_BF16_TILES` 啟動閘門；僅在 [gpu_thor_bf16.py](../../ax-engine-sglang/tests/gpu_thor_bf16.py) 內保留 `TENDEM` 形狀表與 `--tendem` 測試邏輯，即可零服務負擔地重現 kernel 實驗。

### 改變決策的量化門檻與重測項目

- **改變門檻**：若後續排程或算子改版使 Tendem GDN BF16 投影不再被 CUTLASS 遮蔽（[thor-tile-profiles.json](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tile-profiles.json) 顯示 joint span 縮短），且 8-slot C8 HTTP 吞吐與補充時間在配對重啟中穩定正成長，才重新評估導入。Qwen4 若要自動啟用，須解除 `_SOURCE` 雜湊綁定並驗證跨版本數值一致性。
- **發布前重測**：異動開關後須重跑 CPU 合約測試、`gpu_thor_bf16.py`（`check_shape`、`check_transitions`）、`doctor` / `defaults.py` 預檢測試，並在目標發布 wheel 上執行配對冷啟動 HTTP 吞吐與數值一致性驗證。

### 關鍵問題與殘餘風險

1. **串流重疊抵銷收益**：[thor-tile-profiles.json](../../docs/reports/data/2026-12-17-thor-nvfp4/thor-tile-profiles.json) 顯示 Tendem C8 的 48 次 BF16 投影有 7.65/7.73 ms 與 CUTLASS 重疊；縮減 tile 雖省下 5.53 ms，卻使 CUTLASS 從 18.574 增至 19.344 ms、joint span 增加 0.88 ms。
2. **高度脆弱的版本鎖定**：[ax_thor_bf16.py](../../ax-engine-sglang/ax_engine_sglang/ax_thor_bf16.py) 的 `_check_backend` 與 `install` 硬鎖 PyTorch `2.14.1+cu130`、Triton `3.8.0` 及四個 SGLang 函式 `_SOURCE` SHA-256。
3. **指令集切換未證明通用捨入等價**：16/32-row tile 編譯為 `mma.sync`（原為 `tcgen05.mma`），僅在已測形狀與輸入下驗證位元一致。

**殘餘風險**：`mma.sync` 與 `tcgen05.mma` 的硬體捨入差異在未測試的極端激活分佈或未來編譯器/驅動更新下仍可能引發輸出漂移。
