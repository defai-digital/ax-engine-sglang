先讀評審技能，再依指定順序對照外掛與 1.0.1 上游原始碼做唯讀檢查。

技能要求唯讀評審；接著讀指定外掛、上游對照與安裝相關檔案。先確認工作樹與閱讀清單。

`sampling_renorm.py` 路徑與清單不符，接著定位該檔與 `build_speculative_verify_target_probs` 的實作。

接著把還沒對完的量化、安裝與錨點檢查補齊，再寫評審結論。

唯讀評審完成，工作樹未改。`v101/layers/` 只有 `sampler.py`，量化、`flashinfer_backend.py`、`sampling_renorm.py` 不在副本內。

**1. 樹 worker 補丁落空（高，已在原始碼證實）**  
`ax-engine-sglang/ax_engine_sglang/worker_gen.py:96` 從原始檔複製並改名為 `DFlashTreeWorkerV2`。`ax_dflash_kv_graph.py:157`、`ax_dflash_kv_direct.py:150`、`ax_dflash_plan.py:114` 只改 `DFlashWorkerV2`。`config.py:371-378` 允許這些旗標與樹並存。  
觸發：`FC1_DFLASH_TREE` 加上 KV graph、KV direct 或 plan reuse。  
現象：沒有 active 日誌，走原生較慢路徑；plan 的注意力端已全域改寫，worker 的序長改寫沒套上。  
修正：`worker_gen.install()` 之後對 `DFlashTreeWorkerV2` 再掛同一組方法。  
驗證：樹服務應出現 graph、direct 或 plan reuse 日誌。

**2. 有 seed 時目標分布與 AR 不同（高，路徑已證實，頻率差屬推測）**  
`ax_dflash_sampling.py:34-35` 在 `sampling_seeds` 非空時退回原生。`--enable-deterministic-inference` 會讓每列都有 seed（`sampling_params_pool.py:238-241,274-275`）。AR 改走 pytorch，先 top-k 再對剩餘質量做 top-p（`sampler.py:389-392,832-839`）。原生 DFlash 是稀疏 top-k 再調整 top-p（`dflash_utils.py:1268-1318`）。  
觸發：樹取樣加上 deterministic 或請求 seed。  
現象：cutoff 平手時支援集與 AR 不同，過程不報錯。  
修正：seed 批次改用與 AR pytorch 相同的過濾。  
驗證：固定 seed，比對 AR 與驗證的 target support。

**3. softmax 核心不同（中，推測）**  
聯合路徑用 `torch.softmax`（`ax_dflash_sampling.py:56`）。AR 與 EAGLE 用取樣 softmax（`sampler.py:284`，`eagle_utils.py:1082`）。  
觸發：未 seed 的聯合批次。  
現象：機率有微小差，接受率改變。  
修正：改呼叫 `sampling_softmax`。  
驗證：同一 logits 比對兩種 softmax 後的 support。

**4. 安裝與 doctor（中，已在原始碼證實）**  
手動指令（`README.md:99-100`、`docs/README.md:20`、`ax-engine-sglang/README.md:22-23`）只釘 torch cu134。`install.sh:46-57` 會檢查 FlashInfer，不合格就停。`doctor.py:256-260,482` 把錯的 torch 或 FlashInfer 當警告，結束碼 0。  
觸發：乾淨環境照文件 pip。  
現象：FlashInfer 版本不符仍可 serve。  
修正：文件補上 FlashInfer 釘選與安裝後檢查；doctor 改為錯誤。  
驗證：乾淨 venv 安裝後核對三個版本。SGLang 1.0.1 實際依賴的 FlashInfer 版本，副本沒有套件中繼資料，沒有把握。

**5. 檢查器會遮住消失的名稱（中，已在原始碼證實）**  
`scripts/check_sglang_anchors.py:62-67` 允許 day0 名稱。執行期名稱只要在 SGLang 任一處出現就通過（`:368-370`）；`is_all_greedy` 仍是 `eagle_utils.py:651` 的參數名。`check_generated` 呼叫 `_patched_source(source)` 時沒傳 `_tree_accept`（`:449`）。  
觸發：1.0.1 刪掉取樣屬性，或 `_tree_accept` 失去聯合過濾。  
現象：檢查器仍通過。  
修正：依接收者型別檢查，並把 `_tree_accept` 傳入產生碼檢查。  
驗證：暫時拿掉 `_tree_accept` 的聯合呼叫，檢查器應失敗。

**題 1.** 未 seed、無 min-p、同時 top-k 與 top-p 時，`joint_probs` 與 AR 的 mask 擷取同為原分布交集（`ax_eagle_sampling.py:26-30`，`sampler.py:449-464`）。sampling mask 有補 `spec_sampling_mask`。稀疏驗證在 `need_top_p` 時不合格。min-p 不走聯合路徑。浮水印有接 `request_top_p_renorm`，函式本體不在副本，沒有把握。seed 批次見第 2 項。

**題 2.** 查過，這條路徑沒有另見列規則錯誤。1.0.1 的混合貪婪只允許原生 DFLASH 重播。`top_ks<=1` 與原生 greedy mask 相同（`dflash_worker_v2.py:2165`）。略過稀疏驗證是必要的，因為稀疏接受不走 selector hook。

**題 3.** `dspark_accept`、`uno_utils`、`dspark_verify`、`spec_sampling_mask` 都有改掛。EAGLE 在 1.0.1 已自行聯合過濾，外掛不改是正確的。`maybe_enable_silu_fp4_quant_fusion` 已對上 `qwen3_5.py:1178`。樹 worker 落空見第 1 項。副本裡 `dspark/__init__.py` 是空的，`from ...dspark import dspark_accept` 能否匯入沒有把握。

**題 4.** 無法對照原生量化與 FlashInfer 後端，輸出型別、bias、SM90/SM100/SM110/SM120 分派沒有把握。verify attention 的 `runner_ids` 與 `plan` 和 `dflash_info.py:146-156` 相符。

**題 5、6.** 見第 4、5 項。

本機搜尋已結束，沒有找到可對照的 SGLang 1.0.1 安裝原始碼。量化路徑、FlashInfer 後端與 `sampling_renorm.py` 仍只能依離線副本判斷；先前評審結論不變。
