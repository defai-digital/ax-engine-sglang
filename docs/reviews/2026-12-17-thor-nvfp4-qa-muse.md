本審查僅讀取檔案與搜尋，未執行任何測試。

## 發現（依嚴重度）

**1. SM110 分頁融合路徑缺乏同 forward 原生對比**
檔案：[qsa_short_context.py](../../ax-engine-sglang/ax_engine_sglang/qsa_short_context.py)，函數 `forward_cuda`；[qsa_prefill.py](../../ax-engine-sglang/ax_engine_sglang/qsa_prefill.py)，函數 `paged_blocks`。
觸發：在 Thor 上目標驗證且 `defer_block_expansion=True`、列數 ≤32、SM110 時走融合核心。報告中的索引 oracle 在 SM120 上執行，只會走 torch 後備路徑。
預期失效：索引靜默錯誤並污染注意力選擇。
最小緩解：在 SM110 上重跑同 forward 原生對比，或暫時停用該分支回到原生路徑。

**2. 樹 builder 可能在目標圖捕獲內做巢狀捕獲（假設）**
檔案：[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py)，函數 `BatchedLatticeBuilder.__init__`；[fc1_branch64.py](../../ax-engine-sglang/ax_engine_sglang/fc1_branch64.py)，函數 `_verify_batched`。
觸發：新伺服器首次出現某個 `(bs, n)` 批次，若該輪落在 `capture_one_shape` 內，建構會執行同步加內層圖捕獲。
預期失效：啟動失敗。
最小測試：在外層圖捕獲下觸發首次 B2–B4 輪，確認預建或延後捕獲，而非巢狀捕獲。

**3. 取樣緩衝重配後直接拋錯停機**
檔案：[ax_btree.py](../../ax-engine-sglang/ax_engine_sglang/ax_btree.py)，函數 `LatticeBuffers.check`；[ax_lattice.py](../../ax-engine-sglang/ax_engine_sglang/ax_lattice.py)，函數 `_store_lattice`。
觸發：builder 建構後，較大批次觸發取樣緩衝重配。
預期失效：服務中 `RuntimeError` 停機。
最小緩解：預配最大批次緩衝，或重建受影響 builder 而非拋錯；測試重配後再跑一輪。

**4. 更新基準強制 16 節點，量到的是政策而非預設實現**
檔案：[bench_thor_v1_refresh.py](../../benchmarks/sglang/bench_thor_v1_refresh.py)，函數 `launch_config`；[defaults.py](../../ax-engine-sglang/ax_engine_sglang/defaults.py)，函數 `_plan_btree_nodes`。
觸發：4 slots 下基準設 `AX_BTREE_NODES_BY_BATCH=2:16`，但預設在此槽數保持 32 節點。
預期失效：175.6 對 154.6 的差異來自輸出分歧（僅 1/24 相同），被誤讀為加速。
最小緩解：分開輸出保持車道與政策車道，並斷言節點表與回報每輪時間加提交 token 數。

## 最高風險後備

QSA 超出融合邊界（SM110 列數 >32、非延遲展開、SM120 分頁、預填 >256 列）仍留在捷徑 torch 路徑，而非回到原生路徑。此路徑在圖重播下未被同等驗證，風險最高。

## 證偽吞吐量主張

針對 32 對 16 節點：固定同一接受路徑重播，或比較每輪時間與每輪提交 token 數。若正規化後領先消失，則 tok/s 主張只是政策效應。

## 建議

- SM110 MoE 啟動預設：可出貨。範圍窄，顯式設定勝出，且修復缺少 `g1_scale_c` 的啟動失敗。
- 有界 QSA 移植：暫緩。等 SM110 同 forward oracle 與近邊界測試。
- DFlash2 樹圖緩衝重用：暫緩。等巢狀捕獲與重配生命週期測試。
