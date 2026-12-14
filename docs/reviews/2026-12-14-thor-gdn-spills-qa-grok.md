我先依指定順序讀 `_prepare`、`_finish`、`tree_gdn` 與相關呼叫路徑，只做離線評審。

1. 最先實測 `ax_btree_kernels.py` 的 `_finish`，並維持 `tree_gdn` 與 `ax_gdn_verify_tiles.py` 的 `tree_finish_launch`。載入 S0 前先算 `Pq = tl.dot(q, tl.trans(k)) * D`，再算完 Wk，讓 k 在 S0 進場前結束。D 的暫存位置由同尺寸的 Pq 接上，淨空出來的主要是 k。S0 到位後連續計算 `vn = U - tl.dot(Wk, S0)` 與 `proj = tl.dot(q * eG[:, None], S0)`，寫出 vn，最後保持 `o = proj + tl.dot(Pq, vn)`。四個 `tl.dot` 的形狀、精度與累積順序不變，也不增加全域讀寫。BV=128、四個 warp 時，S0 約占每緒 128 個暫存器，k 約 32 個，多於現有每緒 112 位元組的溢位，有機會去掉 28 條 LDL 與 22 條 STL。代價是 Pq 會與 S0 同時存活；若 q、U、Wk 與點積累加器仍一起留下，溢位只會縮小。四筆請求時 48 層 `_finish` 只占驗證 graph 核心時間 4.6%，溢位消失仍可能帶不動整段時間。

2. 最容易出錯的是把 Pq 當成 `_prepare` 寫入 X 的 A。A 乘了 beta 並去掉對角，`tree_gdn` 接著會原地求逆；Pq 保留對角且不乘 beta。`fc1_fused.py` 的 `fused_batched` 把 aux 的鍵、值、增益留給後續快照，`_finish` 必須原樣寫回。若改由 `_finish` 把 Pq 寫進共用緩衝，BV=64 時 Dv 分成兩個程式，同一頭會同時寫入。負的 slot 仍要先夾到 0 再讀 S0，並照寫 o 與 vn。`bench_tree_finish.py` 的 `measure` 在奇數輪把最後一個 slot 設為 -1，重放後以 uint8 比對輸出與這三個 aux。將重排版加入 BV=64 與 BV=128，在 32 節點、4 與 8 筆請求上對 stock 做同一比對。

3. 採納要同時看到：生產用的 BV=128、四 warp cubin 已無 stack、LDL 與 STL，而且 32 節點、4 到 8 筆請求的 graph 中位數快於現有 bv128，差距大於十五次樣本波動，四個張量位元全等。任一項失敗就停止，保留現有寬 tile；探測先用獨立變體。應直接排除把 Pq 與 q 乘 eG 移進 `_prepare`。q 乘 eG 可以覆寫 `tree_gdn` 裡暫存的 q，但 Pq 每層仍要多寫一次，再由 `_finish` 多讀一次；4 到 8 筆請求、48 個頭、32 節點約為 0.75 到 1.5 MiB。X 已被求逆占用，鍵也不能改成縮放值。這段流量大於核內早算 Pq，放出的暫存器卻不會多過一個 k 區塊。
