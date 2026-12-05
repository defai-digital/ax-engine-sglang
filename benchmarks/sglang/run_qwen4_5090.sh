#!/usr/bin/env bash
# Run one Qwen4 RTX 5090 server, or its streaming client, in the chosen engine environment.
set -euo pipefail

route=${1:-}
port=${PORT:-31857}
python=${PYTHON:-python}
host=127.0.0.1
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
    exec "$python" "$(dirname "$0")/bench_qwen4_dflash2.py" "$2" "$3" \
      --url "http://$host:$port/v1/completions" --model "${SERVED_MODEL:-qwen}" \
      --stream-token-ids --seed 42 --max-tokens 128 --concurrency "${clients[@]}"
    ;;
  stock|ax|vllm|vllm-dflash|trt) ;;
  *) echo "Usage: $0 {stock|ax|vllm|vllm-dflash|trt|bench|bench-restart}" >&2; exit 2 ;;
esac

: "${TARGET:?Set TARGET to the NVFP4 target checkpoint}"
case "$route" in
  stock|ax)
    : "${DRAFT:?Set DRAFT to the RadixArk DFlash2 checkpoint}"
    flags=(
      --host "$host" --port "$port" --served-model-name qwen --trust-remote-code
      --tp-size 1 --context-length 1792 --max-running-requests 4
      --mem-fraction-static 0.94 --max-total-tokens 8192 --disable-radix-cache
      --disable-flashinfer-autotune --skip-server-warmup --random-seed 42 --kv-cache-dtype bf16
      --cuda-graph-max-bs-decode 4 --cuda-graph-backend-prefill breakable
      --cuda-graph-bs-prefill 32 64 128 256 --min-free-slots-delay 1
      --speculative-algorithm DFLASH --speculative-draft-model-path "$DRAFT"
      --speculative-dflash-block-size 4 --speculative-use-block-verification
    )
    if [[ "$route" == stock ]]; then
      export SGLANG_PLUGINS=benchmark-no-plugins
      exec "$python" -m sglang.launch_server --model-path "$TARGET" "${flags[@]}" \
        --speculative-draft-kv-cache-dtype bf16
    fi
    export SGLANG_PLUGINS=ax-engine AX_ALLOW_UNTESTED_SGLANG=1 AX_QSA_SHORT_CONTEXT=1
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
