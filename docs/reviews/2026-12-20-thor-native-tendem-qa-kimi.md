### 1. 載入與相容性

`ax-engine-sglang/ax_engine_sglang/plugin.py:96-101` 對 standalone replay 啟用既有 per-instance helper，可修正所述 QKV 寬度錯配，且具冪等保護。但 `tree_requested=True` 會跳過它；沿用 `benchmarks/sglang/run_tendem_thor.sh:27` 的 lattice、chain graph、SSM 環境將再次載入失敗。原生命令須清除這些變數並選擇 `DFLASH`。

目前 mixed 在 1.0.0 仍會被 `compat.py:98`、`doctor.py:231` 的 day-0 版本鎖及 `config.py:257` 的 replay 禁令拒絕；只改 `defaults.py` 不足。

### 2. 旗標選擇

若原生 chain controls 通過，建議沿用 `AX_DFLASH_MIXED_GREEDY`，增加互斥的 Tendem-replay 分支。新環境旗標只增加組合；更簡單的是在 launcher/client 增加明確的 `native-mixed` 選項，內部設定同一旗標。

新分支須全部符合：

- SGLang 1.0.0、`AX_AUTO_DEFAULTS=1`、原生 `DFLASH`、replay=1。
- `tree_requested=False`、無 `AX_DRAFT_MODEL`、單 SM110、TP/PP/DP1。
- 指定 48-layer/48-head Qwen3.8 dense NVFP4 target；DFlash2 drafter 且符合 `is_tendem_nvfp4`。
- deterministic、非 RL、Triton target、width 8、top-k 1、block verification off。
- 通過現有 `_plan_gdn_chain_replay` 全部檢查。

舊 Qwen4/day-0 條件保持原樣，兩分支互斥。

### 3. Go/no-go

- `check_qwen4_mixed.py:94-107` 保留預設 Qwen4 斷言；另選 Tendem 模式，斷言 DFLASH、deterministic、Triton、width 8、no-block、radix-off 及有效 `spec_verify_ct`。
- 八槽兩次全新啟動：以原生自身 C1 為準，跑五種 peers、正反順序、完成/斷線輪替；所有 survivor/replacement 全 exact，事後 C1 相符且 KV 歸零。任何差異即 no-go。
- 將 `gpu_dflash_mixed.py` 移植到 1.0.0 的 filter 後 refresh 流程，同時保留 day-0 回歸。覆蓋 B4/B8、top-k -1/2/20、seeded/unseeded、cutoff/reverse/tie；sampled rows 的 length、bonus、trim、RNG、offset、proposal cleanup、logits 全不變，greedy rows 符合 argmax oracle。
- 實測 code/math/chat 在 C1/C4/C8 的純 greedy、混合及 sampled-only throughput、延遲、acceptance；chain 與 tree 分列基準，target-alone 差異另報。
