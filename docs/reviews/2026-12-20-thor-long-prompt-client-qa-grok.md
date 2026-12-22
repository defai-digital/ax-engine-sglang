有阻擋項。1,792 與 4,096 的十組長度仍會執行；8,192 只在傳入 `--context-length 8192` 時替換向量。`probe` 以 `dict(zip(order, times))` 把 TTFT 對回輸入序。`passed` 一律要求四次滿載、序列隔離、撤回為 0、控制回覆復原；只有 deterministic 或 `--require-exact` 才因並行差異失敗。強制停止後會重跑 64-token 控制句。

1. `check_thor_capacity.py` 的 `probe` 與 `main`。`max_at_full >= sum(輸入長)` 把已解碼 token 與頁面對齊算進輸入駐留。其他請求的輸出可補上尚未完成的 prefill。分塊 1,024 或 2,048 時，8,192 的第三組可在缺約 `(slots-1)×256` 個輸入 token 時通過。重現：四槽、輸入和 31,744、樣本 `num_running_reqs=4` 且 `num_used_tokens=32,511`，`full_bursts` 仍加一。修正：滿載樣本改要求 `sum(輸入+預算)-預算`，此樣本必須失敗。

2. `probe` 內的 `request`。錯開延遲用批次索引 `i`。倒序只改執行緒排隊，索引 0 仍延遲 0，但 `order` 記成已倒序。重現：八槽、`k>=8`、`order=[7..0]`，索引 0 最先送出。修正：延遲改跟 `order` 的位置，並斷言倒序時索引 7 最先到達。

3. `streaming`。第三欄寫死 `budget`，`fixed` 讀 `completion_tokens` 並允許比 `output_ids` 多 1。`probe` 比整個 tuple。deterministic 會把相同 token 判成改變，偏移等於輸出長度。重現：兩邊皆 `finish=length`、`len(ids)=budget`、`completion_tokens=budget+1`，`differences` 仍為 `[[i, budget]]`。修正：串流讀伺服器計數；兩邊同為 `len` 或 `len+1` 時不算輸出改變。
