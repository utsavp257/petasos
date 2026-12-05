#!/usr/bin/env bash
# Run the full experiment pipeline. Env: SKIP_DATA=1 skips dataset build (keeps eval caches valid),
# GENERATIONS=N sets evolve/search budget (default 8), START_AT=<stage> skips the stages before it (resume).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

GENERATIONS="${GENERATIONS:-8}"
SKIP_DATA="${SKIP_DATA:-0}"
START_AT="${START_AT:-}"
mkdir -p logs results
n=0

stage() {  # stage <name> <command...>
  local name="$1"; shift
  n=$((n + 1))
  if [ -n "$START_AT" ]; then
    if [ "$name" != "$START_AT" ]; then echo "SKIP  $name"; return 0; fi
    START_AT=""
  fi
  local log; log="$(printf 'logs/%02d-%s.log' "$n" "$name")"
  local t0=$SECONDS
  echo "[$(date -u +%FT%TZ)] START $name: $*" | tee "$log" >/dev/null
  if ! "$@" >>"$log" 2>&1; then
    echo "[$(date -u +%FT%TZ)] FAIL $name" >>"$log"
    echo "FAIL  $name  (see $log)"; tail -n 15 "$log"
    exit 1
  fi
  echo "[$(date -u +%FT%TZ)] END $name" >>"$log"
  echo "OK    $name  $((SECONDS - t0))s  | $(grep -v '^\[' "$log" | tail -n 1 | cut -c1-120)"
}

stage smoke uv run python -m harness.scripts.smoke
if [ "$SKIP_DATA" != "1" ]; then
  stage build_dataset uv run python -m harness.scripts.build_dataset
  stage add_injection_cases uv run python -m harness.scripts.add_injection_cases
fi
stage eval_g0001 uv run python -m harness.eval g-0001 --split both
stage evolve uv run python -m harness.evolve --generations "$GENERATIONS"
stage immune uv run python -m harness.immune
stage search uv run python -m harness.search --generations "$GENERATIONS" --seed 0
stage baselines uv run python -m harness.baselines
stage audit uv run python -m harness.scripts.audit_runs
stage final uv run python -m harness.final
stage plots uv run python -m harness.plots
echo "Done. Results in results/ (final.json, baselines.json, evolution.png, test_comparison.png)."
