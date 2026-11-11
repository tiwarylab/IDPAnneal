#!/bin/bash
# generation_and_backmapping/run_backmap.sh
#   ./run_backmap.sh <run.yaml> --run-id ID [--seeds "0 42"] [--emit-structures] [--emit-provenance]
# Backmaps each seed's TM samples to idpanneal_<seed>.pkl, using training.pkl as
# the reference. CPU work; run after run_generation.sh has produced the samples.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"            # generation_and_backmapping/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
LT="$FRAMEWORK/learning_thermodynamics"
ENV="$LT/tools/idp-env"
TMPKG="$LT/tm/thermodynamic-maps"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; CLI_SEEDS=""; EMIT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --seeds)  CLI_SEEDS="$(echo "$2" | tr ',' ' ')"; shift 2 ;;
    --emit-structures) EMIT="$EMIT --emit-structures"; shift ;;
    --emit-provenance) EMIT="$EMIT --emit-provenance"; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_backmap.sh <run.yaml> --run-id ID [--seeds \"0 42\"] [--emit-structures] [--emit-provenance]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/generation.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
BASE="$RUNS/$NAME/$RUN_ID"
OUT="$BASE/generation_and_backmapping"
mkdir -p "$OUT"
record_config "$CFG" "$OUT/generation.used.yaml"
REF="$OUT/training.pkl"
[ -f "$REF" ] || { echo "ERROR: no reference $REF (run run_reference.sh first)"; exit 1; }
echo "=== backmap: $NAME / $RUN_ID ==="

y () { "$MM" run -p "$ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG')).get('$1','');print(v if not isinstance(v,list) else ' '.join(map(str,v)))"; }
SEEDS="$(y seeds)"; [ -n "$SEEDS" ] || SEEDS=42
[ -n "$CLI_SEEDS" ] && SEEDS="$CLI_SEEDS"
echo "    seeds: $SEEDS"
export PYTHONPATH="$TMPKG/src"
export TM_PKG_DIR="$TMPKG"
for SEED in $SEEDS; do
  echo "--- seed $SEED ---"
  TM_DIR="$BASE/learning_thermodynamics/tm_seed${SEED}"
  SAMP="$OUT/samples_seed${SEED}"
  [ -d "$SAMP" ] || { echo "ERROR: no samples at $SAMP (run run_generation.sh --seeds $SEED first)"; exit 1; }
  "$MM" run -p "$ENV" python "$MODULE/backmap.py" \
    --config "$CFG" --samples-dir "$SAMP" --reference "$REF" \
    --metadata "$TM_DIR/outputs/training/run_metadata.pt" \
    --out "$OUT/idpanneal_${SEED}.pkl" $EMIT \
    --structures-dir "$OUT/backmapped_structures_seed${SEED}"
done
echo "=== backmap done -> $OUT/idpanneal_<seed>.pkl ==="
