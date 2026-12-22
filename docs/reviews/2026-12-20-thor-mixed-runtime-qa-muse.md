## 需阻擋合併

1. 已證實：`mixed`是否啟用無法由檢查辨別。`benchmarks/sglang/check_tendem_mixed.py:settings`只驗版本、槽數、重演與注意力，未驗`AX_DFLASH_MIXED_GREEDY`。兩次control啟動也能通過`chain`檢查。影響：on/off配對可能同態。最小修正：比對兩側日誌`selected greedy rows at width 8`，或把旗標納入`server_info`/`doctor`。
2. 已證實：採樣對照無效。`check_tendem_mixed.py:sampled_control`在`audit`後執行，歷史已分岔；`docs/reports/data/2026-12-17-thor-nvfp4/tendem-mixed-release.json:pairs`首對`same_sampled`為0/72。影響：不能區分伺服器RNG歷史與补丁效果。最小修正：同服器內重跑採樣控制兩次；若自比亦低，則只驗greedy，採樣改驗通過與多樣性。
3. 已證實程式路徑，需查證觸發：`ax-engine-sglang/ax_engine_sglang/ax_dflash_mixed.py:wrap_selector`只容許寬度4、8，但`defaults.py:_plan_gdn_chain_replay`容許16，`config.py:validate`未擋`mixed+16`。重現：重演加`mixed`並用16寬，首個混合批次拋錯。最小修正：啟動期拒絕非4、8，或擴充並補裝置測試。

裝置層同輸入同RNG狀態檢查通過，見`ax-engine-sglang/tests/gpu_dflash_mixed.py:check`，只證明同一次selector呼叫保留採樣列，不解釋跨請求0/72。`torch.rand`語義屬上游，未在本地證實，不猜測。

## 量測區分力

`audit`用同服器序列greedy參考，能分離同批次tie問題；192/192相對167/192可信。但採樣控制缺同服器重複、缺全新同歷史重啟、缺逐呼叫路由與greedy旗標紀錄，故不能分離同一次呼叫、RNG歷史、路由切換。目標一致性另計：chain與樹、目標各僅2/24相符，不可當等價。

合併條件：補同服器採樣自比；附兩側混合selector日誌；文件明寫需建新C1，不宣稱等於目標。

效能：未證實回歸。可比負載是全greedy同併發串流，首對差約0.3%且雜湊全同；混合tok/s因生成長度不同不可比。裝置微測5至9%只是隔離accept成本。

## 可延後與取捨

可延後：跨chunk、grammar、logprob、長時間輪替、寬度16、旗標可觀測性硬化。

可接受為選用設定，因greedy在固定鏈內完整修復，樹與確定性保留，版本已釘選，腳本固定寬八。但在上述對照補齊前，不可作預設，也不可宣稱採樣跨重啟可重現。
