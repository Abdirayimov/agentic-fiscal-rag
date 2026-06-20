#!/usr/bin/env bash
# Run a few end-to-end queries against a built index.
#
#   ./scripts/demo.sh                  # uses configs/default.yaml
#   ./scripts/demo.sh configs/bge_m3.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:-configs/default.yaml}"

echo "### Same question, two effective dates -> two article versions"
fiscal-rag --config "$CONFIG" query "QQS stavkasi necha foiz" --as-of 2024-01-01
fiscal-rag --config "$CONFIG" query "QQS stavkasi necha foiz" --as-of 2021-01-01

echo "### Computation with full audit trail"
fiscal-rag --config "$CONFIG" query "daromad solig'i stavkasini hisobla" \
    --as-of 2024-01-01 --base 5000000 --formula soliq_summasi
