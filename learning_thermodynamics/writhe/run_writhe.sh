#!/bin/bash
# writhe/run_writhe.sh
#   ./run_writhe.sh <run.yaml> [--run-id ID] [--submit]
#     --submit   run as a SLURM GPU job (writhe.sl) instead of inline
# Reads module-3 MD from runs/<sys>/<rid>/multitemp_aamd/ and writes writhe SPIB
# inputs to runs/<sys>/<rid>/learning_thermodynamics/writhe/. Uses a GPU for writhe.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"            # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"; ENV="$MODULE/tools/writhe-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; SUBMIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_writhe.sh <run.yaml> [--run-id ID] [--submit]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

read FASTA CGMD NAME < <("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/writhe.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
MT="$RUNS/$NAME/$RUN_ID/multitemp_aamd"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/writhe"
[ -d "$MT" ] || { echo "ERROR: no multitemp_aamd at $MT (run module 3 first)"; exit 1; }
mkdir -p "$OUT"
record_config "$CFG" "$OUT/writhe.used.yaml"
echo "=== learning_thermodynamics/writhe: $NAME / $RUN_ID ==="

if [ "$SUBMIT" = "1" ]; then
  sed -e "s|__MM__|$MM|g" -e "s|__WRITHE_ENV__|$ENV|g" \
      -e "s|__MT_DIR__|$MT|g" -e "s|__OUT_DIR__|$OUT|g" -e "s|__CFG__|$CFG|g" \
      -e "s|__WRITHE_PY__|$MODULE/writhe/run_writhe.py|g" \
      "$MODULE/writhe/writhe.sl" > "$OUT/writhe.sl"
  ( cd "$OUT" && sbatch writhe.sl )
  echo "=== writhe submitted; results -> $OUT ==="
else
  CUDA=""; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && CUDA="--cuda"
  "$MM" run -p "$ENV" python "$MODULE/writhe/run_writhe.py" --mt-dir "$MT" --out-dir "$OUT" --config "$CFG" $CUDA
  echo "=== writhe stage done -> $OUT ==="
fi
echo "    point spib.yaml feature_dir at $OUT (and set features: writhe)"
