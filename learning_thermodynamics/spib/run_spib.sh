#!/bin/bash
# spib/run_spib.sh
#   ./run_spib.sh <run.yaml> [--run-id ID] [--prep-only]
# Reads AMINO colvars from runs/<sys>/<rid>/learning_thermodynamics/amino/,
# runs the SPIB prep (PCA+KMeans labels + config.ini), then submits the GPU SLURM.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"            # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
AENV="$MODULE/tools/idp-env"      # prep uses sklearn (CPU) -> idp-env is fine
SENV="$MODULE/tools/idp-env"
SPIB_SRC="$MODULE/spib/spib_src"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"
CFG="$MODULE/config/spib.yaml"
ensure_config "$CFG"

RUN_YAML=""; CLI_RUN_ID=""; PREP_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --prep-only) PREP_ONLY=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_spib.sh <run.yaml> [--run-id ID] [--prep-only]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

read FASTA CGMD NAME < <("$MM" run -p "$AENV" python "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$AENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
AMINO_DIR="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/amino"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/spib"
[ -d "$AMINO_DIR" ] || { echo "ERROR: no AMINO output at $AMINO_DIR (run AMINO stage first)"; exit 1; }
mkdir -p "$OUT"
record_config "$CFG" "$OUT/spib.used.yaml"
record_config "$RUN_YAML" "$RUNS/$NAME/$RUN_ID/run.used.yaml"
echo "=== SPIB: $NAME / $RUN_ID ==="

# 1) prep: labels + config.ini (override config's dirs with the schema paths)
"$MM" run -p "$AENV" python "$MODULE/spib/prep_spib.py" \
  --config "$CFG" --amino-dir "$AMINO_DIR" --out-dir "$OUT"

[ "$PREP_ONLY" = "1" ] && { echo "prep-only: config.ini + labels ready in $OUT"; exit 0; }

# 2) fill the SLURM placeholders + submit from the output dir
sed -e "s|__SPIB_ENV__|$SENV|g" -e "s|__SPIB_SRC__|$SPIB_SRC|g" -e "s|__MM__|$MM|g" \
    "$MODULE/spib/spib.sl" > "$OUT/spib.sl"
( cd "$OUT" && sbatch spib.sl )
echo "=== SPIB submitted; results -> $OUT/SPIB_* ==="
echo "After training completes, analyze with:"
echo "  $MM run -p $SENV python $MODULE/spib/analyze_spib.py --spib-out $OUT --dt-frames <dt>"
