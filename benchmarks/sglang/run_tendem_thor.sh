#!/usr/bin/env bash
# Four- or eight-slot Qwen3.8-27B NVFP4 + Tendem NVFP4 benchmark server on SM110.
set -euo pipefail

action=${1:-serve}
slots=${2:-4}
profile=${3-throughput}
if [[ $# -gt 3 || ( "$action" != serve && "$action" != doctor ) ||
      ( "$slots" != 4 && "$slots" != 8 ) ||
      ( "$profile" != throughput && "$profile" != deterministic && "$profile" != deterministic-unchunked &&
        "$profile" != mixed ) ]]; then
  echo "Usage: $0 [serve|doctor] [4|8] [throughput|deterministic|deterministic-unchunked|mixed]" >&2
  exit 2
fi
: "${TARGET:?Set TARGET to the Qwen3.8-27B NVFP4 checkpoint}"
: "${DRAFT:?Set DRAFT to the mixed Tendem NVFP4 DFlash2 checkpoint}"

check_setting() {
  local name=${1%%=*}
  if [[ -n "${!name:-}" && "${!name}" != "${1#*=}" ]]; then
    echo "The Thor benchmark uses $1. Unset $name or use the general AX launcher." >&2
    exit 2
  fi
}

for setting in AX_AUTO_DEFAULTS=1 AX_GDN_CHAIN_REPLAY=1 AX_TREE_SAMPLING=0 AX_BTREE_NATIVE=0 \
               AX_THOR_BF16_TILES=0 \
               AX_CHAIN_ATTN= AX_CHAIN_SCHEDULE= AX_CHAIN_WIDTH_BY_BATCH= AX_POLICY_MODE=static \
               AX_GDN_RECURRENT_VERIFY=0 AX_GDN_UNPACKED_DECODE=0 AX_NVFP4_VERIFY_PARITY=0; do
  check_setting "$setting"
done
if [[ "$profile" == mixed ]]; then
  # Keep the same verifier when sampled requests enter or leave a greedy batch.
  algorithm=DFLASH
  width=8
  settings=(AX_AUTO_DEFAULTS=1 AX_GDN_CHAIN_REPLAY=1 AX_DFLASH_MIXED_GREEDY=1)
  for setting in AX_LATTICE=0 AX_CHAIN_WIDTH= AX_CHAIN_GRAPH_WIDTHS= AX_CHAIN_DRAFT_WIDTHS= \
                 AX_SSM_POSITIONS=0 AX_BTREE=0 AX_BTREE_NODES_BY_BATCH=0 FC1_FUSED=0 \
                 FC1_TREE64=0 FC1_BRANCH_PILOT=0 AX_DRAFT_MODEL=; do
    check_setting "$setting"
  done
else
  algorithm=FC1_DFLASH_TREE
  width=16
  # The state allocator and lattice validation run before the model defaults.
  settings=(AX_TREE=1 AX_LATTICE=1 AX_CHAIN_WIDTH=8 AX_CHAIN_GRAPH_WIDTHS=8 AX_CHAIN_DRAFT_WIDTHS=8 AX_SSM_POSITIONS=8)
  for setting in "AX_BTREE=$slots" FC1_FUSED=1 FC1_TREE64=1 FC1_BRANCH_PILOT=1 AX_DFLASH_MIXED_GREEDY=0; do
    check_setting "$setting"
  done
fi
# With unit pages, SGLang 1.0.0 reserves 2 * max(15 * 2, verify tokens)
# ahead of the committed length. Budget for 32 nodes unless the caller
# selects a wider tree. This leaves the user-visible context unchanged.
context=4096
case "${FC1_TREE_N:-32}" in
  16|32) reserve=64 ;;
  *) reserve=128 ;;
esac
if [[ "$profile" == throughput ]]; then
  options=(--page-size 1 --chunked-prefill-size 512)
  # Measured for this 4,096-token context. The general launcher keeps
  # FlashInfer attention, which is faster with long contexts.
  if [[ "${FC1_TREE_N:-32}" == 32 ]]; then
    options+=(--attention-backend triton)
    if [[ "$slots" == 8 ]]; then
      export AX_BTREE_NODES_BY_BATCH="${AX_BTREE_NODES_BY_BATCH:-2:32,5:16}"
    fi
  fi
else
  if [[ "$profile" != mixed ]]; then
    # Keep 32 nodes at every batch size to avoid a change in greedy replies.
    for setting in AX_TREE_TAIL=1 AX_TREE_LMAX=99 AX_TREE_BRANCH_PENALTY=0 FC1_CHAIN_FIRST=0; do
      check_setting "$setting"
    done
    settings+=(AX_AUTO_DEFAULTS=1 AX_BTREE_NODES_BY_BATCH=0 FC1_TREE_N=32 AX_TREE_TEMP=1.55)
  fi
  settings+=(SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM=0)
  options=(--enable-deterministic-inference --attention-backend triton)
  prefill_graphs=(32 64 128 192 256 320 384 448 512 640 768 896 1024)
  if [[ "$profile" != deterministic-unchunked ]]; then
    # A 1,024-token chunk can leave just one token. The graph runner
    # accepts at most 2x padding, so 32 alone misses tails below 16.
    prefill_graphs=(2 4 8 16 "${prefill_graphs[@]}")
    # Use the same headroom for the native chain and the tree. For the
    # 15-step tree reserve 2 * ceil((63 + 15) / 64) * 64 * 2.
    reserve=512
    options+=(--page-size 64 --chunked-prefill-size 1024 --max-prefill-tokens 16384)
  else
    # Keep an unsplit control. One long prompt can exceed the batch budget.
    options+=(--page-size 1 --chunked-prefill-size -1 --max-prefill-tokens 1024)
  fi
  options+=(--cuda-graph-bs-prefill "${prefill_graphs[@]}")
fi
for setting in "${settings[@]}"; do
  check_setting "$setting"
  export "$setting"
done

exec "${PYTHON:-python}" -m ax_engine_sglang.cli "$action" "$TARGET" \
  --speculative-algorithm "$algorithm" --speculative-draft-model-path "$DRAFT" \
  --speculative-num-draft-tokens "$width" --fp4-gemm-backend flashinfer_cutlass \
  --host 127.0.0.1 --port "${PORT:-30517}" --served-model-name qwen --tp-size 1 \
  --trust-remote-code --random-seed 42 --disable-radix-cache \
  --disable-flashinfer-autotune --max-running-requests "$slots" --cuda-graph-max-bs-decode "$slots" \
  --context-length "$context" --max-total-tokens "$(((context + reserve) * slots))" --mem-fraction-static 0.85 \
  "${options[@]}"
