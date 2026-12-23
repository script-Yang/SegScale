#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
nodes="${NNODES:-1}"
if [[ "$nodes" == 1 ]]; then
    rendezvous=(--standalone)
else
    rendezvous=(--node-rank "${NODE_RANK:?Set NODE_RANK}" --master-addr "${MASTER_ADDR:?Set MASTER_ADDR}" --master-port "${MASTER_PORT:-29500}")
fi
exec torchrun --nnodes "$nodes" --nproc-per-node "${NPROC_PER_NODE:-8}" "${rendezvous[@]}" -m sft.train "$@"
