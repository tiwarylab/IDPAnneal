#!/bin/bash
# amino/run_amino.sh
#   ./run_amino.sh <run.yaml> [--run-id ID]
# Reads module-3 MD trajectories from runs/<sys>/<rid>/multitemp_aamd/
# and writes AMINO + SPIB-prep outputs to runs/<sys>/<rid>/learning_thermodynamics/amino/
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"            # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"; ENV="$MODULE/tools/idp-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"
CFG="$MODULE/config/amino.yaml"

RUN_YAML=""; CLI_RUN_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_amino.sh <run.yaml> [--run-id ID]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

read FASTA CGMD NAME < <("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
MT="$RUNS/$NAME/$RUN_ID/multitemp_aamd"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/amino"
[ -d "$MT" ] || { echo "ERROR: no multitemp_aamd at $MT (run module 3 first)"; exit 1; }
mkdir -p "$OUT"
echo "=== learning_thermodynamics/amino: $NAME / $RUN_ID ==="
"$MM" run -p "$ENV" python "$MODULE/amino/run_amino.py" --mt-dir "$MT" --out-dir "$OUT" --config "$CFG"
echo "=== AMINO stage done -> $OUT ==="
