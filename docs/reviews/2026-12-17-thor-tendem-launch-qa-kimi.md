**建議**：採用明確 opt-in、嚴格限定範圍的 `AX_QUALITY_PROFILE=fast`，再提供只負責設定此 profile 的 benchmark launcher；保留目前四變數配方作為對照。`fast` 僅涵蓋指定 Tendem pairing、Qwen3.8-27B NVFP4／DFlash2、SM110、SGLang 1.0.0、單 GPU 及 4／8 slots。其他啟動維持目前行為；明確 env／CLI 設定優先，`AX_AUTO_DEFAULTS=0`、parity、verified 的語義不得改變。

**兩個主要失敗模式**

1. **早期與晚期解析選出不同路線。**
   `defaults.py:resolve_attention()` 會提前規劃 Triton，但不寫入 env，且捕捉例外後放棄選擇；晚期 `defaults.py:resolve()` 在早期未選擇時會移除 Triton 與 node table。若 `fast` 只在晚期補齊 replay／batched-tree 設定，`tree_attention_sm110()` 與 `tree_rounds_as_measured()` 便可能早晚不一致，實際啟動不再是實測配方。四個預設必須由同一個純 `plan()` 在兩階段得出，並保持 pairing 讀取、cache 清除及重入行為一致。

2. **SSM 配置與實際圖寬不一致。**
   pairing 的 block 16 不代表 chain／SSM 應配置 16；實測值是三者寬度 8、`AX_SSM_POSITIONS=8`，tree 則使用 fused commit。過晚注入設定、沿用过期 `PluginConfig`，或略過 `config.py:PluginConfig.validate()`／`server_args_error()`，會使圖寬、配置與記憶體預算不一致。安裝順序還涉及 `plugin.py:_install_tree_hooks()` 與 `ax_state_cap.py` 的模組級 `POS`。

**不可靜默削弱的約束**：不能只憑 `tendem.json` 存在就啟用；`tendem.py:pairing_notes()` 對 target／revision 不符僅給提示。`fast` 必須額外核對 target、runtime、單 GPU 與 slots，且不得覆寫明確 backend／width 或繞過 auto-defaults opt-out。

**最低檢查（皆未執行）**

- **CPU**：擴充 `test_defaults.py`、`test_tendem.py`，比較 `fast` 與四變數配方的完整 resolved env／args；覆蓋 4／8 slots、早晚 hooks、重入、doctor、明確覆寫、錯誤 pairing／平台／runtime、parity／verified 及 auto-defaults off。驗證最終 `PluginConfig` 與 `server_args_error()`。
- **Device**：Thor 上分别冷啟動 4／8 slots，與手動配方 A/B；核對 `/server_info`、解析日誌、graph widths、SSM 配置及 16／32-node 切換。跑 stream／fixed 全客戶端數，八槽涵蓋 C5 以上；兩種選擇方式應逐 token 相同，另對加速前基線做數值品質評分，因 greedy 回覆允許改變。
