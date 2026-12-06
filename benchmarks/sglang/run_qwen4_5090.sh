#!/usr/bin/env bash
# Run Qwen4 with the RTX 5090, RTX PRO 6000 or Jetson Thor benchmark profile.
set -euo pipefail

route=${1:-}
port=${PORT:-31857}
python=${PYTHON:-python}
host=127.0.0.1
case "${QWEN4_BENCH_PROFILE:-rtx5090}" in
  rtx5090)
    slots=4
    capacity=(--context-length 1792 --mem-fraction-static 0.94 --max-total-tokens 8192)
    ;;
  thor)
    slots=4
    capacity=(--context-length 1792 --mem-fraction-static 0.60 --max-total-tokens 8192)
    ;;
  rtx-pro-6000-hc)
    slots=4
    case "${QWEN4_HC_MEMORY_BUDGET:-}" in
      tight) fraction=0.31 ;;
      roomy) fraction=0.75 ;;
      *) echo "QWEN4_HC_MEMORY_BUDGET must be tight or roomy" >&2; exit 2 ;;
    esac
    capacity=(--context-length 1792 --mem-fraction-static "$fraction" --max-total-tokens 8192)
    ;;
  rtx-pro-6000)
    slots=8
    capacity=(--context-length 2048 --mem-fraction-static 0.75 --enable-metrics)
    case "$route" in
      vllm|vllm-dflash|trt) echo "This profile covers SGLang launches" >&2; exit 2 ;;
    esac
    ;;
  *) echo "Unknown QWEN4_BENCH_PROFILE" >&2; exit 2 ;;
esac
case "$route" in
  bench|bench-restart)
    if [[ $# != 3 || -e "$3" ]]; then
      echo "Usage: $0 {bench|bench-restart} PROMPTS.json NEW_RECEIPT.json" >&2
      exit 2
    fi
    clients=(1 2 4 4 2 1)
    if [[ "$route" == bench-restart ]]; then
      clients=(4 2 1 1 2 4)
    fi
    if [[ "$slots" == 8 ]]; then
      clients=(1 2 4 8 8 4 2 1)
      if [[ "$route" == bench-restart ]]; then clients=(8 4 2 1 1 2 4 8); fi
    fi
    exec "$python" "$(dirname "$0")/bench_qwen4_dflash2.py" "$2" "$3" \
      --url "http://$host:$port/v1/completions" --model "${SERVED_MODEL:-qwen}" \
      --stream-token-ids --seed 42 --max-tokens 128 --concurrency "${clients[@]}"
    ;;
  stock|stock-matched|ar|ax|ax-defaults|ax-tune|ax-moe|ax-hc|vllm|vllm-dflash|trt) ;;
  *) echo "Usage: $0 {stock|stock-matched|ar|ax|ax-defaults|ax-tune|ax-moe|ax-hc|vllm|vllm-dflash|trt|bench|bench-restart}" >&2; exit 2 ;;
esac

: "${TARGET:?Set TARGET to the NVFP4 target checkpoint}"
case "$route" in
  stock|stock-matched|ar|ax|ax-defaults|ax-tune|ax-moe|ax-hc)
    flags=(
      --host "$host" --port "$port" --served-model-name qwen --trust-remote-code
      --tp-size 1 --max-running-requests "$slots" "${capacity[@]}" --disable-radix-cache
      --disable-flashinfer-autotune --skip-server-warmup --random-seed 42 --kv-cache-dtype bf16
      --cuda-graph-max-bs-decode "$slots"
    )
    if [[ "$route" == ax-tune ]]; then
      case "${QWEN4_TUNE_WIDTH:-}" in
        4|8) flags+=(--speculative-dflash-block-size "$QWEN4_TUNE_WIDTH") ;;
        *) echo "QWEN4_TUNE_WIDTH must be 4 or 8" >&2; exit 2 ;;
      esac
      case "${QWEN4_TUNE_PREFILL:-}" in
        small) flags+=(--cuda-graph-bs-prefill 32 64 128) ;;
        bounded) flags+=(--cuda-graph-bs-prefill 32 64 128 256) ;;
        *) echo "QWEN4_TUNE_PREFILL must be small or bounded" >&2; exit 2 ;;
      esac
    elif [[ "$route" == ax-moe ]]; then
      case "${QWEN4_MOE_BACKEND:-auto}" in
        auto) ;;
        flashinfer_cutlass) flags+=(--moe-runner-backend flashinfer_cutlass) ;;
        *) echo "QWEN4_MOE_BACKEND must be auto or flashinfer_cutlass" >&2; exit 2 ;;
      esac
      if [[ -n "${QWEN4_MOE_RECORD_DIR:-}" ]]; then
        : "${QWEN4_MOE_ADMIN_KEY:?MoE recording requires a local admin key}"
        export SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR="$QWEN4_MOE_RECORD_DIR"
        flags+=(--expert-distribution-recorder-mode per_token --admin-api-key "$QWEN4_MOE_ADMIN_KEY")
      fi
    elif [[ "$route" != ax-defaults ]]; then
      flags+=(--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 32 64 128 256)
    fi
    if [[ "${QWEN4_BENCH_PROFILE:-rtx5090}" == thor &&
          ( "$route" == stock || "$route" == stock-matched || "$route" == ar ) ]]; then
      flags+=(--moe-runner-backend flashinfer_cutlass)
    fi
    if [[ "$route" == ar ]]; then
      export SGLANG_PLUGINS=benchmark-no-plugins
      exec "$python" -m sglang.launch_server --model-path "$TARGET" "${flags[@]}"
    fi
    : "${DRAFT:?Set DRAFT to the RadixArk DFlash2 checkpoint}"
    flags+=(--speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
            --speculative-use-block-verification)
    if [[ "$route" != ax-defaults && "$route" != ax-tune && "$route" != ax-moe ]]; then
      flags+=(--speculative-dflash-block-size 4)
      if [[ "$route" != stock-matched && "$route" != ax-hc || "$slots" == 8 ]]; then
        flags+=(--min-free-slots-delay 1)
      fi
    fi
    if [[ "$route" == stock || "$route" == stock-matched ]]; then
      export SGLANG_PLUGINS=benchmark-no-plugins
      exec "$python" -m sglang.launch_server --model-path "$TARGET" "${flags[@]}" \
        --speculative-draft-kv-cache-dtype bf16
    fi
    if [[ "$route" == ax-hc ]]; then
      # Shared native/stable lane; the retest harness explicitly sets AX_QWEN4_STABLE_HC.
      flags+=(--speculative-draft-kv-cache-dtype bf16)
      # Allow a matched explicit backend on either architecture. The pinned
      # ARM stack's automatic TRTLLM route lacks g1_scale_c for this target.
      case "${QWEN4_HC_MOE_BACKEND:-auto}" in
        auto) ;;
        flashinfer_cutlass) flags+=(--moe-runner-backend flashinfer_cutlass) ;;
        *) echo "QWEN4_HC_MOE_BACKEND must be auto or flashinfer_cutlass" >&2; exit 2 ;;
      esac
    fi
    export SGLANG_PLUGINS=ax-engine AX_ALLOW_UNTESTED_SGLANG=1 AX_QSA_SHORT_CONTEXT="${AX_QSA_SHORT_CONTEXT:-0}"
    exec "$python" -m ax_engine_sglang.cli serve "$TARGET" "${flags[@]}"
    ;;
  vllm|vllm-dflash)
    spec='{"method":"mtp","num_speculative_tokens":3}'
    if [[ "$route" == vllm-dflash ]]; then
      : "${DRAFT:?Set DRAFT to the RadixArk DFlash2 checkpoint}"
      spec=$("$python" -c 'import json, sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=7)))' "$DRAFT")
    fi
    exec "$python" -m vllm.entrypoints.cli.main serve "$TARGET" --host "$host" --port "$port" \
      --served-model-name qwen --trust-remote-code --tensor-parallel-size 1 --max-model-len 1792 \
      --max-num-seqs 4 --gpu-memory-utilization 0.94 --disable-prefix-caching \
      --disable-flashinfer-autotune --kv-cache-dtype auto --language-model-only --speculative-config "$spec"
    ;;
  trt)
    exec trtllm-serve serve "$TARGET" --backend pytorch --trust_remote_code --host "$host" \
      --port "$port" --max_seq_len 1792 --max_batch_size 4
    ;;
esac
