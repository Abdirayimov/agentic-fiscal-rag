#!/usr/bin/env bash
# Regenerate the synthetic corpus and build the DB-less index.
#
#   ./scripts/build_index.sh                       # hashing embedder (no deps)
#   ./scripts/build_index.sh configs/bge_m3.yaml --embedder bge-m3
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/default.yaml}"
shift || true

python corpus/generate_corpus.py
fiscal-rag --config "$CONFIG" quality
fiscal-rag --config "$CONFIG" index "$@"
