## 結論

最優先只做 `grid` 置換：保持 `32×32` 分塊與點積不變，僅讓同 `(layer,head)` 的 `ik/iv` 相鄰發射，以改善 `K/V/G/A` 重用。此改動逐位驗證最易，不碰算術順序。

暫緩「第二維至多 16 即截為 16 路徑」：省載入但改 `tl.dot` 的 `K`，逐位相等須實測，且需按 `BS` 分流核心。

## 具體位置

- 單請求快照：[快照核心](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L101)（`lh/ik/q/iv/which`、`BS` 遮罩、`tf32x3`、`maximum` 箝位）。
- 單請求發射與原地：[原地寫回](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L278)（`OS2=0`、`dst=slot`）及非 `POS` 發射。
- 檢查點先於覆寫：[追蹤檢查點](../../ax-engine-sglang/ax_engine_sglang/fc1_fused.py#L189)。
- 批次快照：[批次快照](../../ax-engine-sglang/ax_engine_sglang/ax_btree_kernels.py#L150)（`Ends+which*B+b`、`flat-b*NN`、負值早退）。
- 驗證形狀：[驗證規格](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py#L144)兩處 `spec_steps` 決定 `accept_index` 第二維。
- 對照缺口：[批次對照](../../ax-engine-sglang/tests/gpu_btree_kernels.py#L122)有快照與檢查點逐位對照；[基準](../../benchmarks/sglang/bench_tree_finish.py#L45)僅量產生輸出與中間結果，未含提交。
- 啟用條件：[預設](../../ax-engine-sglang/ax_engine_sglang/defaults.py#L1072)與 `說明`限 SM110、16/32 節點、1–8 請求，且該開關只調最後投影。

## 不應修改

`input_precision='tf32x3'`；`l*OS0` 用 `int64`；`u/ids/slot/dst` 負值語義（單核遮罩存、批次核早退）；`-1` 墊補列讀 `slot 0` 且不存；原地 `node stride 0`；先寫 `track slot` 再原地覆寫；`ends` 兩套佈局與 `flat` 轉本地公式。

## 最小反例與應補檢查

反例：`BS=17` 且有效節點在第 17 欄；`accept` 中段夾 `-1`；`last` 有效但 `track=-1`；`slot=-1` 配有效 `ends`；`track_slots=-1`；`track` 節點異於 `last` 的原地連續寫。

應補：`B=1..8、N=16/32、BS=8/16/32` 下新舊 `grid` 的 `uint8` 逐位比對，含墊補、負值、`POS` 原地及「先檢查點後提交」順序；另加提交微基準，因現有基準無覆蓋。

## 事實與推測

事實（程式可證）：兩核索引、遮罩、早退差異、原地別名、寫入次序相依、基準缺口、開關範圍如上。

推測（須實測）：同頭相鄰發射在 Thor 是否加速；`K=16` 與 `K=32` 點積是否逐位同；提交是否在關鍵路徑。

## 翻轉判斷的量測

若 `profile` 顯示提交佔樹輪時間逾約 5% 且隨 `B` 放大，或 `BS≤16` 專核在上述矩陣全逐位相等並穩定快逾 3%，則採 16 路徑專核；否則只留 `grid` 置換。
