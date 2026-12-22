**Qwen4：預設關閉，保留顯式服務選項。Tendem：從服務路徑移除。** 依據是主配對（各設定四次啟動、啟用順序對調）；較早的單對 Qwen4 試點不算。

## Qwen4（`AX_THOR_BF16_TILES` / `qwen4_tiles`）

維持預設 `0`，只在 `run_qwen4_5090.sh` 的 `thor-deterministic`、Triton draft、寬度 4 或 8 時可開。四 slot 與八 slot 的固定題、回補與串流全部為正：88 題每秒題數 +3.90% 至 +6.72%（16/16），串流 +1.74% 至 +8.47%（48/48），組內變異係數至多 0.31%。2,816 則數值答案、1,152 條串流與逐請求驗證次數都與對照相同，數值序列也對上 target-only。低併發時 target matmul 約省 4.05 ms/replay；扣掉其他 target stream 後，寬度 4 的暴露時間仍由 23.24 降到 20.26 ms（1 client）與 24.10 降到 21.95 ms（8 client）。

不自動開啟。八 slot、寬度 8、八 client 的配對下限只有 +1.40%，p95 首 token 區間重疊（451–460 對 446–461 ms），就緒時間 108.12 增至 111.19 s。16/32 列改編譯成 `mma.sync`。`install` 在 PyTorch 2.14.1+cu130、Triton 3.8.0 或 `_SOURCE` 四段雜湊不符時直接拒絕啟動，做成預設會把 deterministic Qwen4 綁在這支 kernel 上。

翻轉條件：換 stack 後重做同一八 client 配對，下限仍高於 0.31%，且字元與驗證次數不變，才在 `_plan_thor_bf16_tiles` 的既有閘門內自動開啟。

## Tendem（`AX_TENDEM_BF16_TILES` / `tendem_tiles`）

kernel 中位數快 21.93%，客戶端沒有受益。八 slot 回補 −0.39%（0/4）；八 client 串流 −0.36%，四對都是 −0.52% 至 −0.15%。每次 replay 的 48 個 BF16 projection 都與一顆 CUTLASS kernel 完全重疊；八 client 時 7.73 ms 中已有 7.65 ms 重疊，縮短 5.53 ms 後 joint span 增加 0.88 ms，target 啟動間隔 153.097 增至 153.399 ms。1,728 條串流與 1,408 則數值答案及驗證次數不變。

最小可重現方式：留下 `tendem_tiles` 與 `tests/gpu_thor_bf16.py --tendem`，以及 `thor-matmul.json`、`thor-tile-profiles.json`。刪除 `run_tendem_thor.sh` 的旗標、`_plan_thor_bf16_tiles` 的 Tendem 分支，以及 config、plugin、doctor 的服務閘。若日後 profile 顯示這 48 次 projection 不再被 CUTLASS 蓋住，且八 client 四對下限為正，再恢復開關。

## 改開關後要重測

沿用主系列：同模型內四對、順序對調、88 題 normal EOS、128-token holdout、驗證次數、配對內比較。PyTorch、Triton 或雜湊一變，先跑 `gpu_thor_bf16.py`，再跑一輪 HTTP。throughput、mixed 與 8,192 context 不在這次 A/B 內。deterministic 指令若改預設，補 capacity client 的串流重疊；Qwen4 throughput 的並行回覆可以偏離串列對照。

三項限制：八 client、寬度 4 的 Qwen4 p95 首 token（449–465 ms）蓋過對照；Tendem 的 CUTLASS 變長沒有解釋；兩政策共用 `_choose_config`，但 Tendem 的 page、chunk、radix 與 `tendem.json` 閘只服務一個負結果。殘餘風險是 Qwen4 的位元一致只對受測輸入與這個 stack 成立，新編譯器上的 `mma.sync` 仍可能改答案。
