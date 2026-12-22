## 結論：可以做，但只限離線的裝置端探測

10.06/67.48 ms 約佔目標 kernel 總時間 14.9%。即使遞迴更新快 30%，收益也只有約 3 ms（4.5%）。實驗值得做，但上限有限。

**風險最高的地方：** `ax_gdn_recurrent.py:44-51`。`_select_recurrent_launch_config` 同時被 decode 和 verify 呼叫，全域改它會連 AR decode 一起改。同檔第 21-25 行的註解記錄 SM12x 上 BV 為 4 時 bit 已經改變。`ax_gdn_verify_tiles.py:31` 也一樣：16 寬的 ring tile 在 B200 上改變了 5/24 的輸出。

**現有的 `gpu_gdn_recurrent_check.py` 不能代表這個情境：** 它用 HV=48，而且 `verify()` 一定會補上線性 parent table。它沒有覆蓋 HV=32、也沒有覆蓋「無 parent table、state 不經捨入直接延續」的 dense chain。

**最小的代表性探測需要涵蓋：**
- 形狀：N=1..8、T=4、H=16、HV=32、K=V=128，BF16 的 q/k/v，FP32 state 加 intermediate 快照，`retrieve_parent_token=None`
- packed beta 捨入開與關兩種
- BV ∈ {32, 16, 8, 4} × num_warps ∈ {1, 2}
- 在 CUDA graph replay 下比較輸出、快照和最終 state

## 偽陽性來源（三項）

1. **參考值也套用了同一個 selector。** 用 monkeypatch 改 selector 時，`kernel.decode` 參考值也會跟著變窄，比對永遠會過。排除方式：在另一個未 patch 的行程中用原本 BV=32 產生參考 tensor，先存檔或算 hash，再逐 bit 比對。
2. **合成輸入測不出差異。** 隨機的小數值輸入可能剛好不觸發 K 歸約順序的差異。排除方式：從伺服器擷取 30 層真實的 q/k/v/a/b/state，再加多個隨機 seed；beta 捨入開與關都要測。
3. **微基準的計時失真。** 在 BV=4 時，program 數是 BV=32 的 8 倍。單獨計時加上熱 L2，佔用率優勢會被放大。每請求每層的 state 是 2 MiB，加上快照約 64 MiB。排除方式：
   - 在 graph 內交錯 A/B，至少 15 個樣本取中位數
   - 輪換 state 讓它超出 L2
   - 檢查 nvpmodel 和時脈
   - 最後在伺服器 profile 中確認時間確實下降

## Go / no-go 門檻與最小調度範圍

**Go 需要同時滿足：**
- 所有層、N=1..8、beta 開與關，輸出、快照和提交後的 state 與原本 BV=32 逐 bit 相同
- graph 內的遞迴時間至少少 1.0 ms（≥10%），且樣本離散度小於收益的一半
- HTTP 測試：deterministic launcher 在 holdout C1/C4/C8 上 0 筆輸出不同
- C8 平均請求時間改善至少 2%（伺服器間差異約 1%）

**No-go：** 任何 bit 差異都直接排除在 deterministic launcher 之外。BV=4 預期不會過，BV 為 8 或 16 才有機會。

**若證據成立，最小範圍是：**
- 新增明確的 opt-in 旗標，預設關閉
- 只在 capability (11,0)、非 KDA、K=V=128、H=16、HV=32、FP32 state、target verify、`cache_steps==4`、N≤8、有快照、parent 為 None 時生效
- 用 `_wrap_ring` 那種 ContextVar 方式只限定 verify 呼叫，不全域修改 selector，decode 保持不動
