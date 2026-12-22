## 阻擋合併

沒有已證實、必須改碼才能合併的實作缺陷。啟動閘與 wrapper 一致：`run_tendem_thor.sh` 的 `mixed` 固定 `DFLASH`、寬度 8、`AX_GDN_CHAIN_REPLAY=1`、`AX_DFLASH_MIXED_GREEDY=1`；`defaults._plan_mixed_selector` 要求 SM110、確定性 Triton、無 block verification；`ax_dflash_mixed.wrap_selector` 先跑原 selector 再只改 greedy 列。首對 `tendem-mixed-release.json` 的 C1 雜湊在 on/off 相同，混合 greedy 為 192/192（off 為 167/192）。

**需查證（合併前勿當抽樣已過）：** `check_tendem_mixed.sampled_control` 在 `audit` 之後才送三種 seeded 純採樣。off 的混合 greedy 接受長度不同，verify 次數已分叉（例如 plain 2035 vs 1990），之後的 0/72 與伺服器 RNG 歷史糾纏。裝置層 `gpu_dflash_mixed.check` 在同一 seed 下抽樣列與 Philox 通過。進行中的全新伺服器／同歷史對照完成前，0/72 不能歸因於 wrapper。最小修正：把 `sampled_control` 放到獨立冷啟動（或先於 `audit`），並在同歷史下重複同一 24 題。

`check_stream_reuse` 的 live 在 on/off 皆 `require_exact` 通過；短波無法取代固定混合批次閘。

## 量測能否區分

| 因素 | 現況 |
|---|---|
| 同一次 selector | `gpu_dflash_mixed` 分緩衝、同 seed 對照；可區分 |
| 伺服器 RNG 歷史 | 首對 `sampled_control` 不能；隔離測試未完成 |
| 路由切換 | `mixed` 為原生 chain；診斷表已拆開 tree；`is_tendem_chain` 只在 `check_tendem_mixed.settings` |
| 目標一致性 | 同機 C1 對；chain 對 tree／AR 約 2/24，本設定不主張那條相等 |

合併條件：八槽與四槽、兩方向混合 greedy 對本機 C1 皆 192/192；同質 greedy C1 雜湊 on/off 相同；隔離後的 seeded 抽樣對照有結論；grammar／logprob／跨 chunk／長輪替不得預先算通過。效能：同負載固定混合批次 all_mixed 約 174.2 vs 174.9 tok/s，勿拿樹狀吞吐或 Qwen4 8×8 HTTP 比。

## 可延後與結論

可延後：`check_stream_reuse` 未呼叫 `is_tendem_chain`；混合 companion 未帶 `sampling_seed`；live 對 tie 不敏感。

**接受為選用 `serve {4,8} mixed`：** 它固定 chain、修 greedy tie，樹狀／確定性樹設定仍關閉此旗標。在 RNG 隔離與四槽複本完成前維持 experimental，並以本機 chain C1 為 greedy 基準。
