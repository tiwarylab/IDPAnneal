#!/bin/bash
# clustering / run_module.sh
#   ./run_module.sh <run.yaml> [--run-id ID] [--force]
# Reads the module-1 pool at runs/<system>/<run_id>/conformation_pool/ and
# writes cluster centers to runs/<system>/<run_id>/clustering/.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"

ENV="$MODULE/tools/env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"   # reuse run-spec/run-id parsing
THIS_MODULE="clustering"

RUN_YAML=""; CLI_RUN_ID=""; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --force)  FORCE=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_module.sh <run.yaml> [--run-id ID] [--force]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $1"; exit 1; }
FORCEFLAG=""; [ "$FORCE" = "1" ] && FORCEFLAG="--force"

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")" || { echo "ERROR: run-spec failed (bad run file or env?)"; exit 1; }
[ -n "$SPEC" ] || { echo "ERROR: run-spec returned nothing for $RUN_YAML"; exit 1; }
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
RUN_ROOT="$RUNS/$NAME/$RUN_ID"
CFG="$RUN_ROOT/config/clustering.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
CP_DIR="$RUN_ROOT/conformation_pool"
OUT="$RUN_ROOT/$THIS_MODULE"
[ -d "$CP_DIR" ] || { echo "ERROR: no conformation_pool at $CP_DIR (run module 1 first)"; exit 1; }
echo "=== clustering: $NAME / $RUN_ID  cgmd=$CGMD ==="

if [ "$("$MM" run -p "$ENV" python "$HELPER" check-collision "$OUT" $FORCEFLAG)" = "stop" ]; then exit 0; fi
record_config "$CFG" "$OUT/clustering.used.yaml"
record_config "$RUN_YAML" "$RUN_ROOT/run.used.yaml"
CGMD_SUB="${CGMD:-calvados}"
"$MM" run -p "$ENV" python "$MODULE/cluster.py" \
  --cp-dir "$CP_DIR" --out-dir "$OUT" --cgmd "$CGMD_SUB" --config "$CFG"
"$MM" run -p "$ENV" python "$HELPER" warn-downstream "$RUN_ROOT" "$THIS_MODULE"
echo "=== clustering done -> $OUT ==="
