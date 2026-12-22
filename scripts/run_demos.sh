#!/usr/bin/env bash
# Runs both ForgeAI demonstrations end to end plus the stretch-goal extras.
# Usage: scripts/run_demos.sh [agent_model] [judge_model] [backend]
#   backend "offline" runs the deterministic smoke test (no model) into runs_offline_smoketest/
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${1:-qwen2.5:7b}"
JUDGE="${2:-llama3.2:3b}"
BACKEND="${3:-ollama}"
OUT="runs"
[ "$BACKEND" = "offline" ] && OUT="runs_offline_smoketest"
COMMON=(--backend "$BACKEND" --model "$MODEL" --judge-model "$JUDGE")
PY="${PYTHON:-python3}"

echo "=== Demo 1: HR policy assistant"
$PY forge.py build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs \
  --answers demos/hr_policy/requester_notes.md --out "$OUT/hr_policy" --overwrite "${COMMON[@]}"

echo "=== Demo 2: ship spares procurement assistant"
$PY forge.py build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs \
  --answers demos/ship_spares/requester_notes.md --out "$OUT/ship_spares" --overwrite "${COMMON[@]}"

echo "=== Stretch: factory vs human baseline (HR)"
$PY forge.py eval --definition baselines/hr_policy_human/agent_definition.json \
  --evals "$OUT/hr_policy/evals/eval_set.json" --out "$OUT/hr_policy_human_baseline_results.json" "${COMMON[@]}"
$PY scripts/compare_baseline.py "$OUT/hr_policy" "$OUT/hr_policy_human_baseline_results.json"

echo "=== Stretch: regression mode (HR leave policy revised)"
$PY forge.py regress --run "$OUT/hr_policy" --docs demos/hr_policy/docs_v2_for_regression \
  --answers demos/hr_policy/requester_notes.md --out "$OUT/hr_policy_regression" --overwrite "${COMMON[@]}"

echo "All done. Start with $OUT/hr_policy/REPORT.md and $OUT/ship_spares/REPORT.md"
