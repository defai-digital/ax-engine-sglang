我先按指定順序讀報告、scheduler diff 與 EAGLE3 relay，只做靜態審查，不改檔、不連主機。

這個原型在第一個真正有請求的循環裡就會把輸出環卡死。Slot 2 保持空白這件事本身通過了斷言，卡住的是 slot 0 和 slot 1 的輸出交換。

## 停滯

`pp_size=2`、`pp_async_batch_depth=1` 時環長是 3。每一輪的輸出收發看的是別的 slot，不是這一輪有沒有啟動 batch。最後一級只在 `mbs[(mb_id+2) % 3]` 有 batch 時才送出；兩級都只在 `mbs[(mb_id+1) % 3]` 有 batch 時才接收。Rank 0 再把上一輪收到的結果轉給 rank 1，而且只在上一輪真的收到時才轉。

三個 slot 都有 batch 時，送和收是配對的，所以先前那個三槽位 run 才能跑完。這個 diff 讓 slot 2 永遠是 `None`，配對在 `mb_id=1` 被拆開：

- 這一輪的接收目標是 slot 2，兩級都跳過接收，rank 0 的轉送狀態被清掉。
- 若 slot 0 或 slot 1 仍有 batch，下一輪 `mb_id=2`（或緊接著的 `mb_id=0`）rank 1 會先等 rank 0 的輸出，而 rank 0 不會送。Rank 0 接著也停在自己的接收上。

因此只要 slot 0 或 slot 1 在一個完整循環裡持有過 batch，保留 slot 的那一輪就會掛住。斷言只檢查 slot 2 的 `running_batch` 與 `last_batch`，掛住之前它是通過的。Proxy 收發仍跟「這一輪有沒有啟動」走，兩級一起跳過，所以特徵接力不是這次卡住的原因；`ax_minimax_pp_eagle3.py` 也沒有 slot 狀態。

## 晚到請求與取消

請求攝入、往下一級轉送、以及結果處理都還在 slot 2 執行，而且發生在輸出交換之前。環一旦停住，後面的攝入不再發生。

- 在 `mb_id=2` 才進等待佇列的請求，兩級都會收到，但要等到下一個允許啟動的 slot 才進 batch。以 `max_running_requests=4` 來看，每個 microbatch 的上限仍是 `4 // 2 = 2`。兩個可啟動 slot 滿了以後，新請求只能等其中一個在自己的下一輪濾掉已完成請求。這是延遲，不是另一條獨立死結。
- 取消若趕在該輪交換之前進入，等待中的請求可以從佇列拿掉；已經在 slot 0 或 1 裡的請求只會被標成結束，KV 要等該 slot 下一次 `get_next_batch_to_run` 才釋放。交換掛住之後，這個清理不會發生，稍後才到的 abort 或 pause 也不會再被讀到。
- Pause 只等 `mbs` 裡非空的項目。Slot 2 一直是 `None`，不會多擋一輪；真正擋住 retract 的是上面的掛住。
- 全域的 chunked prefill 只在有呼叫 `get_next_batch_to_run` 的 slot 上續跑。Slot 2 不會接走這個 chunk，但下一個可啟動 slot 會。512-token chunk 若跨過保留相位，要確認同一個 chunk 沒有被兩個 slot 各建一份 KV。
- Disagg 的 prefill/decode 迴圈沒有這段判斷，三個 slot 仍會接請求。這次實驗不走那條路。

兩級都用 slot 編號做同一個判斷。只有 `_pp_spec_relay`、環長或 `pp_size` 在兩級不一致時，才會變成一級啟動、另一級不啟動，proxy 也會失配。

## 若吞吐量真的上升，要補的不變量

現在這個 diff 還測不到吞吐量。輸出環改成兩級同進同出之後，至少要看到：

1. 兩級都記下保留 slot 2，而且整段 run 裡 slot 2 的 `mbs` 維持 `None`，斷言不觸發。
2. 每一輪的 output send 與對端 recv 數量相同；proxy 只在 slot 0 和 1 實際啟動時成對出現。
3. 同一 rid 只進入兩級的同一個 slot，slot 2 沒有請求。在 slot 2 才到達的請求，會在下一個還有名額的可啟動 slot 被收下，而不是消失。
4. 三種 abort 都能釋放 KV，且對端不再留著該請求：還在佇列、已在 slot 0 或 1、以及剛好在保留相位到達。Pause/retract 在 slot 2 為空時仍能排空。
5. Chunk 續跑不落到 slot 2，也不複製 KV。接受長度、`spec_total_num_accept_tokens` 與 forward 次數對得上實際輸出 token；兩級 seq len 一致。
6. 兩級都在 1、2、4 的 graph bucket 上 replay，層切分維持 34/28，沒有退回 eager。C1、C2、C4 各 8 個請求、每個 64 token，warm-up 除外，同時報吞吐量與 median TTFT。

同一份 workload 的客觀答案只要少於 8/8，或 greedy 的 token id 相對三槽位 run 出現分歧，這次改動就是失敗，不管 tok/s 有沒有上升。

## 什麼結果會否定「批次打包」

先前 depth-1 把 rank 0 的輸出等待從 99.5 ms 降到 11.2 ms，但 24 個 verify step 裡只有 8 個是 size 2。34/28 那次是 18.53 / 33.45 tok/s，size-2 的中位 GPU 時間是 45.8 / 43.8 ms，批次分布相同。假設是：每個 microbatch 上限為 2，第三個可啟動 slot 把四個請求拆碎；停掉它的接納，就會收成兩個 size-2，C4 才會上去。

這個假設被否定的觀察是：size-2 的比例明顯上升，接受長度和 graph replay 仍落在原區間，但在同一張網卡設定下，C4 的 tok/s 與 median TTFT 沒有超過原本三個 slot 都可接納的那次。只看到每步 batch 變大，不能算服務變好。

若等待時間回到大約 99 ms，或 C4 掉回沒有額外 slot 時的約 28 tok/s，那是空 slot 沒有保住輸出重疊，不能解釋成打包有效或無效。C1 只有一個請求，本來就填不滿第二個 slot；C1 變慢而 C4 變快，也不是整體的引擎勝利。

RX 16 µs / 1 frame 是暫時的網卡設定，不是這個 diff 的效果。34/28 的 33.45 tok/s 是在原來的中斷調節下記的。Compact、三槽位、以及 stock，都要在這次 RX-only 設定下各跑一輪再比。網卡不同造成的差距不要算進引擎。
