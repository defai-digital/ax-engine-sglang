#!/usr/bin/env bash
# Run Qwen4 with the RTX 5090, RTX PRO 6000 or Jetson Thor benchmark profile.
set -euo pipefail

route=${1:-}
port=${PORT:-31857}
python=${PYTHON:-python}
host=127.0.0.1
# A speed sweep can leave settings in the environment. Change the draft
# backend or slot count only when requested on this command line.
deterministic=0
if [[ "$route" == thor-throughput || "$route" == thor-deterministic ]]; then
  if [[ "${AX_TENDEM_BF16_TILES:-0}" != 0 ]]; then
    echo "Unset AX_TENDEM_BF16_TILES for Qwen4" >&2
    exit 2
  fi
  if [[ "${QWEN4_BENCH_PROFILE:-thor}" != thor ]]; then
    echo "$route requires QWEN4_BENCH_PROFILE=thor or no profile" >&2
    exit 2
  fi
  if [[ "${AX_AUTO_DEFAULTS:-1}" == 0 ]]; then
    echo "$route needs the Thor backend defaults. Unset AX_AUTO_DEFAULTS." >&2
    exit 2
  fi
  if [[ "${AX_GDN_CHAIN_REPLAY:-0}" != 0 || "${AX_QUALITY_PROFILE:-}" == verified ||
        "${AX_NVFP4_VERIFY_PARITY:-0}" != 0 ]]; then
    echo "$route requires native Qwen4 verification. Unset AX_GDN_CHAIN_REPLAY, AX_QUALITY_PROFILE and AX_NVFP4_VERIFY_PARITY." >&2
    exit 2
  fi
  QWEN4_BENCH_PROFILE=thor
  QWEN4_TUNE_PREFILL=bounded
  export AX_QSA_STABLE_TOPK=0
fi
if [[ "$route" == thor-throughput ]]; then
  if [[ ( $# -ge 2 && "$2" != 4 && "$2" != 8 ) ||
        ( $# -gt 2 && ( $# -ne 4 || "$3" != --width || "$4" != [2-8] ) ) ]]; then
    echo "Usage: $0 thor-throughput [4|8 [--width 2..8]]" >&2
    exit 2
  fi
  if [[ "${AX_DFLASH_MIXED_GREEDY:-0}" != 0 ]]; then
    echo "thor-throughput requires AX_DFLASH_MIXED_GREEDY=0" >&2
    exit 2
  fi
  if [[ "${AX_THOR_BF16_TILES:-0}" != 0 ]]; then
    echo "AX_THOR_BF16_TILES requires thor-deterministic" >&2
    exit 2
  fi
  # Short streaming and normal EOS can favor different widths. Ignore
  # inherited sweep values even when the caller selects a slot count.
  QWEN4_TUNE_SLOTS=${2:-4}
  QWEN4_TUNE_WIDTH=6
  if [[ "$QWEN4_TUNE_SLOTS" == 8 ]]; then QWEN4_TUNE_WIDTH=4; fi
  if [[ $# -eq 4 ]]; then QWEN4_TUNE_WIDTH=$4; fi
  QWEN4_TUNE_DRAFT_ATTENTION=triton
  export AX_QWEN4_STABLE_HC=1 AX_QSA_SHORT_CONTEXT=1 AX_DFLASH_DRAFT_VOCAB=1
  route=ax-tune
elif [[ "$route" == thor-deterministic ]]; then
  if [[ $# -gt 3 || ( $# -ge 2 && "$2" != auto && "$2" != triton && "$2" != flashinfer ) ||
        ( $# -eq 3 && "$3" != 4 && "$3" != 8 ) ]]; then
    echo "Usage: $0 thor-deterministic [auto|flashinfer|triton] [4|8]" >&2
    exit 2
  fi
  if [[ "${AX_DFLASH_DRAFT_VOCAB:-0}" != 0 ]]; then
    echo "thor-deterministic requires AX_DFLASH_DRAFT_VOCAB=0" >&2
    exit 2
  fi
  case "${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM:-0}" in
    0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Nn]|[Oo][Ff][Ff]) ;;
    *) echo "thor-deterministic requires SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0" >&2
       exit 2 ;;
  esac
  # Match the measured deterministic profile even after a speed sweep.
  export AX_QWEN4_STABLE_HC=0 AX_QSA_SHORT_CONTEXT=0
  QWEN4_TUNE_DRAFT_ATTENTION=${2:-triton}
  QWEN4_TUNE_SLOTS=${3:-4}
  QWEN4_TUNE_WIDTH=${QWEN4_TUNE_WIDTH:-8}
  case "${AX_THOR_BF16_TILES-0}:$QWEN4_TUNE_DRAFT_ATTENTION:$QWEN4_TUNE_WIDTH" in
    0:*) ;;
    1:triton:4|1:triton:8)
      case "${SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT:-0}" in
        0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Nn]|[Oo][Ff][Ff]) ;;
        *) echo "AX_THOR_BF16_TILES requires SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT=0" >&2
           exit 2 ;;
      esac
      export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT=0
      export SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0 ;;
    *) echo "Use AX_THOR_BF16_TILES=0, or 1 with Triton draft attention and width 4 or 8" >&2
       exit 2 ;;
  esac
  case "${AX_DFLASH_MIXED_GREEDY-0}:$QWEN4_TUNE_WIDTH" in
    0:*|1:4|1:8) ;;
    *) echo "Use AX_DFLASH_MIXED_GREEDY=0, or 1 with QWEN4_TUNE_WIDTH=4 or 8" >&2
       exit 2 ;;
  esac
  echo "thor-deterministic width=$QWEN4_TUNE_WIDTH AX_DFLASH_MIXED_GREEDY=${AX_DFLASH_MIXED_GREEDY:-0}" >&2
  deterministic=1
  route=ax-tune
fi
case "${QWEN4_BENCH_PROFILE:-rtx5090}" in
  rtx5090)
    slots=4
    capacity=(--context-length 1792 --mem-fraction-static 0.94 --max-total-tokens 8192)
    ;;
  thor)
    slots=4
    case "$route" in
      ax-tune|bench|bench-restart)
        slots=${QWEN4_TUNE_SLOTS:-4}
        if [[ "$slots" != 4 && "$slots" != 8 ]]; then
          echo "QWEN4_TUNE_SLOTS must be 4 or 8" >&2
          exit 2
        fi ;;
    esac
    capacity=(--context-length 1792 --mem-fraction-static 0.60 --max-total-tokens "$((2048 * slots))")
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
  *) echo "Usage: $0 {stock|stock-matched|ar|ax|ax-defaults|ax-tune|thor-throughput|thor-deterministic|ax-moe|ax-hc|vllm|vllm-dflash|trt|bench|bench-restart}" >&2; exit 2 ;;
esac

: "${TARGET:?Set TARGET to the NVFP4 target checkpoint}"
case "$route" in
  stock|stock-matched|ar|ax|ax-defaults|ax-tune|ax-moe|ax-hc)
    flags=(
      --host "$host" --port "$port" --served-model-name qwen --trust-remote-code
      --tp-size 1 --max-running-requests "$slots" "${capacity[@]}" --disable-radix-cache
      --disable-flashinfer-autotune --random-seed 42 --kv-cache-dtype bf16
      --cuda-graph-max-bs-decode "$slots"
    )
    # On the Thor day-0 build, skipping warmup can send /freeze_gc
    # before the listener starts. Keep the other benchmark controls as run.
    if [[ "${QWEN4_BENCH_PROFILE:-rtx5090}" != thor || "$route" != ax-tune ]]; then
      flags+=(--skip-server-warmup)
    fi
    if [[ "$route" == ax-tune ]]; then
      if (( deterministic )); then
        flags+=(--enable-deterministic-inference)
      fi
      width=${QWEN4_TUNE_WIDTH:-}
      if [[ "$width" != 4 && "$width" != 8 &&
            ( "${QWEN4_BENCH_PROFILE:-rtx5090}" != thor || "$width" != [2-8] ) ]]; then
        echo "QWEN4_TUNE_WIDTH must be 4 or 8, or 2 through 8 on Thor" >&2
        exit 2
      fi
      flags+=(--speculative-dflash-block-size "$width")
      if [[ "${QWEN4_BENCH_PROFILE:-rtx5090}" == thor ]]; then
        flags+=(--cuda-graph-backend-prefill breakable)
        if [[ "$slots" == 8 ]]; then
          # Admit one waiting request as soon as a slot opens on a full server.
          flags+=(--min-free-slots-delay 1)
        fi
        case "${QWEN4_TUNE_DRAFT_ATTENTION:-auto}" in
          auto) ;;
          flashinfer|triton)
            flags+=(--speculative-draft-attention-backend "$QWEN4_TUNE_DRAFT_ATTENTION") ;;
          *) echo "QWEN4_TUNE_DRAFT_ATTENTION must be auto, flashinfer or triton" >&2; exit 2 ;;
        esac
      elif [[ "${QWEN4_TUNE_DRAFT_ATTENTION:-auto}" != auto || -n "${QWEN4_TUNE_SLOTS:-}" ]]; then
        echo "Draft attention and slot overrides require QWEN4_BENCH_PROFILE=thor" >&2
        exit 2
      fi
      case "${QWEN4_TUNE_PREFILL:-}" in
        small) flags+=(--cuda-graph-bs-prefill 32 64 128) ;;
        bounded) flags+=(--cuda-graph-bs-prefill 32 64 128 256) ;;
        1024|2048)
          if [[ "${QWEN4_BENCH_PROFILE:-rtx5090}" != thor ]]; then
            echo "Larger prefill graphs require QWEN4_BENCH_PROFILE=thor" >&2
            exit 2
          fi
          flags+=(--cuda-graph-bs-prefill 32 64 128 256 512 1024)
          if [[ "$QWEN4_TUNE_PREFILL" == 2048 ]]; then flags+=(2048); fi ;;
        *) echo "QWEN4_TUNE_PREFILL must be small or bounded, or 1024 or 2048 on Thor" >&2; exit 2 ;;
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
