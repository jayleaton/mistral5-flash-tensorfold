#!/usr/bin/env bash
# Default live readiness checks for Mistral 5 Flash 422B-A24B on TensorFold.
#
# Runs tensorfold_testkit.readiness against a live OpenAI-compatible server (or --mock)
# covering all three default checks:
#   1. tool_call:           stream=false & stream=true typed/parallel/multiline/tool_choice matrix (+ optional opencode)
#   2. prefix_cache:        multi-turn 6K shared-prefix reuse + interleaved side-request retention
#   3. prefill_utilization: cold prefill sweep (2K..32K) + GPU TDP%/util telemetry + MTP3 acceptance rate
#
# Parameterized purely via environment variables (no hardcoded hosts, IPs, or paths):
#   ENDPOINT               OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)
#   MODEL_NAME             Served model name (default: mistral5-flash)
#   OUT_DIR                Output directory for readiness.json (default: results)
#   ONLY                   Optional comma-separated subset of checks
#   SKIP                   Optional comma-separated checks to skip
#   PREFIX_TOKENS          Shared prefix length for prefix_cache (default: 6144)
#   WARM_TTFT_RATIO_MAX    Max warm/cold TTFT ratio (default: 0.5)
#   DEPTHS                 Comma-separated cold prefill depths (default: 2048,8192,16384,32768)
#   MIN_TDP_PCT            Min GPU TDP% at high util during cold prefill (default: 50.0)
#   MAX_PREFILL_DROP_RATIO Max prefill tok/s drop from first to last depth (default: 2.5)
#   WITH_OPENCODE          Set to 1 to also run real opencode CLI 3-task smoke (default: 0)
#   MOCK                   Set to 1 to run against the local stand-in server (default: 0)
set -euo pipefail

ENDPOINT="${ENDPOINT:-http://127.0.0.1:8080/v1}"
MODEL_NAME="${MODEL_NAME:-mistral5-flash}"
OUT_DIR="${OUT_DIR:-results}"
ONLY="${ONLY:-}"
SKIP="${SKIP:-}"
PREFIX_TOKENS="${PREFIX_TOKENS:-6144}"
WARM_TTFT_RATIO_MAX="${WARM_TTFT_RATIO_MAX:-0.5}"
DEPTHS="${DEPTHS:-2048,8192,16384,32768}"
MIN_TDP_PCT="${MIN_TDP_PCT:-50.0}"
MAX_PREFILL_DROP_RATIO="${MAX_PREFILL_DROP_RATIO:-2.5}"
WITH_OPENCODE="${WITH_OPENCODE:-0}"
MOCK="${MOCK:-0}"

mkdir -p "$OUT_DIR"
OUT_JSON="$OUT_DIR/readiness.json"

cmd=(
    python3 -m tensorfold_testkit readiness
    --model "$MODEL_NAME"
    --prefix-tokens "$PREFIX_TOKENS"
    --warm-ttft-ratio-max "$WARM_TTFT_RATIO_MAX"
    --depths "$DEPTHS"
    --min-tdp-pct "$MIN_TDP_PCT"
    --max-prefill-drop-ratio "$MAX_PREFILL_DROP_RATIO"
    --out "$OUT_JSON"
)

if [[ -n "$ONLY" ]]; then
    cmd+=(--only "$ONLY")
fi
if [[ -n "$SKIP" ]]; then
    cmd+=(--skip "$SKIP")
fi

if [[ "$MOCK" == "1" ]]; then
    cmd+=(--mock)
else
    cmd+=(--url "$ENDPOINT")
fi

if [[ "$WITH_OPENCODE" == "1" ]]; then
    cmd+=(--with-opencode)
fi

"${cmd[@]}"
echo "run_readiness: wrote $OUT_JSON"
