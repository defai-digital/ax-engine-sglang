我先依指定順序讀寫回路徑與檢查點對照，只從程式本身判斷哪些改動可證明、哪些必須實測。

最值得試、且程式上能保住逐位相等的改動，是兩套寫回都把同一 head、同一 `ik` 的四個相鄰 `iv` 區塊放進同一 program，`kk` 與 `weights` 只載一次。每個 `tl.dot` 仍是現在的 32×32、K=32、`input_precision='tf32x3'`。只重排 grid 不會少發載入。

位置在 `fc1_fused.snapshots`（約 105–123 行）與 `fused_commit` 的 grid `[GL*GH, 4, 4 或 ax_q]`（278、296 行），以及 `ax_btree_kernels._snapshots`（158–184 行）與其 grid `[layers*heads, 4, q*B]`（196 行）。`q % 4` 是 V 區塊，`q // 4` 是 last 或 track。四塊互斥，原地視圖 `OS2=0` 時不會互寫。兩套 kernel 要一起改，測試才仍逐位相同。

可證明：每槽狀態 48×48×128×128 FP32＝144 MiB，`new = old*exp(gn)+更新` 必須整面讀寫。K 依 `iv`、V 依 `ik` 各重讀四次；接受長度 L 時，多餘流量約為狀態讀寫的 L/43（L=8 約兩成）。`AX_GDN_TREE_FINISH` 只進 finish 的 `BV` 與 `finish_warps`；`bench_tree_finish.py` 不算 commit。兩處 `spec_steps=min(block_size-1, n-1)` 只限制驗證長度，kernel 仍 `arange(0, 32)`。batched 才做 `flat-b*NN`，並在 `u<0|slot<0|dst<0` 直接返回；`ends` 當局部節點號，索引是 `which*B+b`。單請求 kernel 只讀 `Slot` 第一個元素，負 slot 仍可能寫入。測試的 track 在 b=0，flat 與局部號相同，沒蓋住 b>0。

不應改：`tf32x3`、先乘舊狀態、track 與 working 分兩次發射的次序、上述負值與 padding、`num_warps`（會改 MMA lowering）、不能整除 128 或互相重疊的 tile。K 改 16 會改 tf32x3 的 K 向約化，逐位相等無法由程式證明；`shape[1]>16` 時還會丟掉尾欄。

應補（`torch.equal`）：合併 tile 對照現行；b≥1 且 ends 為局部號、accept 為 flat，另把 flat 塞進 ends 必須不同；路徑中間為 -1、slot=-1、u=-1；track slot 與 working 不同，以及相同時後寫覆蓋；一次發射兩個端點。

推測：寫回受狀態讀寫支配，重讀與縮 K 只動其餘項。若 48 層、B=1 與 8、N=16 與 32、L=1 與 16 的 commit 不到整輪約 2%，兩種改動都不值得。若佔數個百分點，再試合併 tile；只有它與 K=32 的位元全等且時間明顯下降時，才考慮 K=16。
