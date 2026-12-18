#!/usr/bin/env bash
# Two-phase BetterBench 0.6.1 runner for Mistral 5 Flash 422B-A24B on TensorFold.
# Phase 1: --decode --prefill
# Phase 2: --concurrency
# Final:   merge both JSON files via bench/merge_betterbench.py and render markdown report.
#
# Parameterized purely via environment variables (no hardcoded hosts, IPs, or paths):
#   BB_BIN          BetterBench 0.6.1 binary (default: betterbench)
#   ENDPOINT        OpenAI-compatible /v1 endpoint (default: http://127.0.0.1:8080/v1)
#   MODEL_NAME      Served model name (default: mistral5-flash)
#   TARGET_HW       Hardware label (e.g. rtx6000maxq-x1 or gb10-x1)
#   ENGINE_NOTE     Engine provenance note (default: tensorfold-mistral5)
#   QUANT_NOTE      Quant provenance note (default: exl3-tiered)
#   MTP_NOTE        MTP depth note (default: 3)
#   MAX_MODEL_LEN   Max context length passed to BetterBench (default: 460800)
#   BB_CONFIG       Path to bb-config.json (default: bench/bb-config.json)
#   OUT_DIR         Output directory (default: results/betterbench-<target>-<timestamp>)
#   EXTRA_ARGS      Optional extra BetterBench flags (e.g. --greedy)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BB_BIN="${BB_BIN:-betterbench}"
ENDPOINT="${ENDPOINT:-http://127.0.0.1:8080/v1}"
MODEL_NAME="${MODEL_NAME:-mistral5-flash}"
TARGET_HW="${TARGET_HW:-rtx6000maxq-x1}"
ENGINE_NOTE="${ENGINE_NOTE:-tensorfold-mistral5}"
QUANT_NOTE="${QUANT_NOTE:-exl3-tiered}"
MTP_NOTE="${MTP_NOTE:-3}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-460800}"
BB_CONFIG="${BB_CONFIG:-$SCRIPT_DIR/bb-config.json}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/betterbench-${TARGET_HW}-${STAMP}}"

if [[ ! -f "$BB_CONFIG" ]]; then
    echo "run_betterbench: missing config file: $BB_CONFIG" >&2
    exit 2
fi

if ! command -v "$BB_BIN" >/dev/null 2>&1; then
    echo "run_betterbench: BetterBench binary not found: $BB_BIN" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"
cp "$BB_CONFIG" "$OUT_DIR/bb-config.json"

extra_flags=()
if [[ -n "${EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    extra_flags=($EXTRA_ARGS)
fi

health_url="${ENDPOINT%/v1}/health"
if command -v curl >/dev/null 2>&1; then
    if ! curl -sf --max-time 10 "$health_url" >/dev/null 2>&1; then
        echo "run_betterbench: health check failed at $health_url" >&2
        exit 1
    fi
fi

echo ">>> [Phase 1/2] BetterBench --decode --prefill ($TARGET_HW, ctx=$MAX_MODEL_LEN) <<<"
t0="$(date +%s)"
"$BB_BIN" run \
    --no-update-check \
    --endpoint "$ENDPOINT" \
    --model "$MODEL_NAME" \
    --config "$OUT_DIR/bb-config.json" \
    --max-model-len "$MAX_MODEL_LEN" \
    --decode --prefill \
    --name "mistral5-flash-${TARGET_HW}-dec-pf" \
    --note "engine=${ENGINE_NOTE}" \
    --note "quant=${QUANT_NOTE}" \
    --note "tp=1" \
    --note "hardware=${TARGET_HW}" \
    --note "mtp=${MTP_NOTE}" \
    "${extra_flags[@]}" \
    --out "$OUT_DIR/betterbench-dec-pf.json" | tee "$OUT_DIR/betterbench-dec-pf.log"
t1="$(date +%s)"
printf '%s\n' "$((t1 - t0))" > "$OUT_DIR/bb-dec-pf-seconds.txt"
"$BB_BIN" report "$OUT_DIR/betterbench-dec-pf.json" > "$OUT_DIR/betterbench-dec-pf-report.md"

echo ">>> [Phase 2/2] BetterBench --concurrency ($TARGET_HW, ctx=$MAX_MODEL_LEN) <<<"
t2="$(date +%s)"
"$BB_BIN" run \
    --no-update-check \
    --endpoint "$ENDPOINT" \
    --model "$MODEL_NAME" \
    --config "$OUT_DIR/bb-config.json" \
    --max-model-len "$MAX_MODEL_LEN" \
    --concurrency \
    --name "mistral5-flash-${TARGET_HW}-conc" \
    --note "engine=${ENGINE_NOTE}" \
    --note "quant=${QUANT_NOTE}" \
    --note "tp=1" \
    --note "hardware=${TARGET_HW}" \
    --note "mtp=${MTP_NOTE}" \
    "${extra_flags[@]}" \
    --out "$OUT_DIR/betterbench-conc.json" | tee "$OUT_DIR/betterbench-conc.log"
t3="$(date +%s)"
printf '%s\n' "$((t3 - t2))" > "$OUT_DIR/bb-conc-seconds.txt"
"$BB_BIN" report "$OUT_DIR/betterbench-conc.json" > "$OUT_DIR/betterbench-conc-report.md"

echo ">>> Merging two-phase BetterBench results <<<"
python3 "$SCRIPT_DIR/merge_betterbench.py" \
    "$OUT_DIR/betterbench-dec-pf.json" \
    "$OUT_DIR/betterbench-conc.json" \
    "$OUT_DIR/betterbench.json"

"$BB_BIN" report "$OUT_DIR/betterbench.json" > "$OUT_DIR/betterbench-report.md"
echo ">>> Complete: $OUT_DIR/betterbench.json & $OUT_DIR/betterbench-report.md <<<"
