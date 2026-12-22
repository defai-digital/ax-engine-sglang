**錯誤**

未發現需要阻擋啟用的正確性錯誤。`ax_btree_search.py:_expand/_tree` 的 parent-major 展開、`-inf` 遮罩、兩次 PyTorch `topk`、深度與原始排名排序、uint32 ancestor bits、token ID 轉型及 `rank = order - 1` 均與參考實作一致。`ax_btree.py:153 build_trees` 也已將 Triton 配置與啟動置於輸入裝置 context。

**可選改進**

1. `ax_btree.py:133 can_fuse_search`：自動資格目前只辨識 SM110，未辨識已驗證的軟體組合。
   **反證測試：**在其他 Torch/Triton 版本傳入相同合法張量，gate 仍回傳 `True`。
   **最小安全修正：**保留明確 flag 的實驗用途；若改成自動預設，在預設決策層限定 Torch 2.14.1／Triton 3.8，其他版本先跑相同 replay parity matrix。

**高價值後續**

執行計畫中的四次啟動、ABBA 成對比較，fixed 與 streamed 各用 72 個新提示，同時核對完整 token IDs、吞吐與請求延遲。依你提供的數字，建樹節省 293 µs，約為 96 ms target-graph span 的 0.3%，因此伺服器量測是確認實際收益的必要一步。

**啟用判斷**

**可以自動啟用於已量測組合**：SM110、Torch 2.14.1、Triton 3.8，並維持目前 B2–8、15×16 lattice、16／32 nodes 及 unpruned-search gates。所述 captured、synthetic 與 live-server parity 已提供足夠的正確性依據；其他軟硬體組合應各自取得 parity 證據。
