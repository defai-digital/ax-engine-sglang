# SGLang 1.0.1 移植唯讀評審

限制：離線副本缺 `v101/layers/quantization/`、`v101/layers/attention/`、`v101/layers/sampling_renorm.py`，Q4 深層對等與 backend 掛點名無法證實。題目所指根目錄 `install.sh`實際為 `scripts/install.sh`。

## 問題（依嚴重程度）

**1. `flat_kv_weight_t` 在 1.0.1 已改名，KV-direct 必炸，且被免檢藏住 —— 已在原始碼證實**
- 路徑：[ax_dflash_kv_direct.py](ax-engine-sglang/ax_engine_sglang/ax_dflash_kv_direct.py:72)；上游僅有 `flat_kv_weight`（`results/sglang_1_0_1_port/raw/upstream/v101/kernels_ops/speculative/fused_kv_materialize.py:338`）；[check_sglang_anchors.py](scripts/check_sglang_anchors.py:66) 將其免檢。
- 觸發：`AX_DFLASH_KV_DIRECT=1` 且 append 通過守衛（helper 存在、slots/lengths 齊全、block 8、CUDA）。
- 可觀察：`_compatible_pool` 拋 `AttributeError`，forward 中斷。
- 最小修正：改讀 `flat_kv_weight`，並移出 allowlist。
- 驗證：移出後對 1.0.1 wheel 重跑檢查器應報錯；CPU 單測 `_compatible_pool`。

**2. 文件手動安裝未釘 FlashInfer，doctor 只警告 —— 路徑已在原始碼證實，影響推測**
- 路徑：[ax-engine-sglang/README.md](ax-engine-sglang/README.md:22)，[README.md](README.md:99)，[docs/README.md](docs/README.md:20)；[doctor.py](ax-engine-sglang/ax_engine_sglang/doctor.py:256)。
- 觸發：照文件手動裝，且 sglang 依賴允許 `≠0.7.7`（副本無 wheel metadata，未證實）。
- 可觀察：錯版 FlashInfer 下 serve 照跑，joint 採樣行為差異或延遲報錯。
- 最小修正：文件命令加 `'flashinfer_python[cu13]==0.7.7'`；或 doctor 改 error。
- 驗證：乾淨 venv 照文件裝後比對三版本。

**3. `AX_NORM_FP4` 在 H200/Marlin 下靜默做白工 —— 推測**
- 路徑：[ax_norm_fp4.py](ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py:116) 無條件跑 fused kernel，[`:134-135`](ax-engine-sglang/ax_engine_sglang/ax_norm_fp4.py:134) 在 marlin 時丟 stash。
- 觸發：H200 開此 flag（預設 marlin）。
- 可觀察：每層多一次 kernel，只慢不錯；`e2m1x2` 在 SM90 若編不過則變大聲。
- 最小修正：進 fused 前查 `is_marlin()`/SM 版本。
- 驗證：H200 量測開關 step time。

**4. 檢查器結構上會遮住消失名稱 —— 已在原始碼證實（第 1 項即實例）**
- 路徑：[check_sglang_anchors.py](scripts/check_sglang_anchors.py:185) 全域名字集、`64-74` day0 免檢、`150-157` 外部基底放行；day0 原始碼從不被檢查。
- 最小修正：同第 1 項；長期按接收者型別解析。
- 驗證：同第 1 項。

## 查過無問題

- **Q1**：joint 排除 seeded/min-p；watermark 傳 `sampling_info` 與上游一致；sparse 拒 top-p 批次；EAGLE 1.0.1 已內建等價 joint，外掛正確退場。
- **Q2**：mask 與上游一致；`SelectMixedAccept`/`AcceptGreedy` 簽章一致；`target_logits=None` 安全；sparse 對 mixed 關閉。argmax tie 規則按慣例推測一致，未在 GPU 證實。
- **Q3 其餘**：五 consumer 皆實呼叫；selector、`_maybe_build_draft_sampler`、`compute_candidates`、`_append_target_hidden_*`、`generate_attn_arg_prefill`、`qwen3_5` 融合點、plan 錨點皆吻合。
- **Q4 部分**：b12x 觸發窄且驗 cutedsl；humming 形狀正確；minimax 排除 verified。深層無把握。
- **Q5 部分**：`scripts/install.sh:40-58` 驗三版本，不合大聲失敗，無問題。

