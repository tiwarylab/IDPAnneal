#!/bin/bash
# generation_and_backmapping/run_reference.sh
#   ./run_reference.sh <run.yaml> --run-id ID [--validation [--hold-out-training]] [--submit]
# Builds the MD+SPIB reference: training.pkl by default, or validation.pkl with
# --validation (reads traj_joined.nc and takes its scaler from training.pkl).
# CPU work; --submit runs it as a SLURM job (reference.sl).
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
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; VALIDATION=0; SUBMIT=0; HOLDOUT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --validation) VALIDATION=1; shift ;;
    --hold-out-training) HOLDOUT=1; shift ;;
    --submit) SUBMIT=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_reference.sh <run.yaml> --run-id ID [--validation [--hold-out-training]] [--submit]"; exit 1; }
[ "$HOLDOUT" = "1" ] && [ "$VALIDATION" != "1" ] && { echo "ERROR: --hold-out-training requires --validation"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/generation.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
BASE="$RUNS/$NAME/$RUN_ID"
SPIB_DIR="$BASE/learning_thermodynamics/spib"
MD_ROOT="$BASE/multitemp_aamd"
OUT="$BASE/generation_and_backmapping"
mkdir -p "$OUT"
record_config "$CFG" "$OUT/generation.used.yaml"
record_config "$RUN_YAML" "$BASE/run.used.yaml"

PROMOTED="$SPIB_DIR/promoted.json"
[ -f "$PROMOTED" ] || { echo "ERROR: no $PROMOTED — promote a screened SPIB model first (promote_spib.sh)"; exit 1; }
PREFIX="$("$MM" run -p "$ENV" python -c "import json;print(json.load(open('$PROMOTED'))['file_prefix'] or '')")"
[ -n "$PREFIX" ] || { echo "ERROR: promoted.json has no file_prefix (re-run promote_spib.sh)"; exit 1; }

# feature backend: writhe --validation re-projects NEW MD through the writhe
# transform, which needs writhe-env (+ --cuda when a GPU is present). amino and the
# training.pkl build stay on idp-env (they read SPIB representations, no recompute).
FEATURES="$("$MM" run -p "$ENV" python -c "import json,os;p='$SPIB_DIR/tm_manifest.json';print(json.load(open(p)).get('features','amino') if os.path.isfile(p) else 'amino')")"
REF_ENV="$ENV"; CUDA=""
if [ "$FEATURES" = "writhe" ]; then
  REF_ENV="$LT/tools/writhe-env"
  command -v nvidia-smi >/dev/null 2>&1 && CUDA="--cuda"
fi

if [ "$SUBMIT" = "1" ]; then
  SA=( "$RUN_YAML" --run-id "$RUN_ID" ); [ "$VALIDATION" = "1" ] && SA+=( --validation )
  [ "$HOLDOUT" = "1" ] && SA+=( --hold-out-training )
  ( cd "$OUT" && sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" "$MODULE/reference.sl" "${SA[@]}" )
  echo "=== reference submitted ($([ "$VALIDATION" = "1" ] && echo validation || echo training)) -> $OUT ==="
  exit 0
fi

if [ "$VALIDATION" = "1" ]; then
  REFT="$OUT/training.pkl"
  [ -f "$REFT" ] || { echo "ERROR: need $REFT first (run_reference.sh without --validation)"; exit 1; }
  echo "=== validation reference: $NAME / $RUN_ID ==="
  "$MM" run -p "$REF_ENV" python "$MODULE/build_reference.py" \
    --config "$CFG" --spib-dir "$SPIB_DIR" --md-root "$MD_ROOT" \
    --out "$OUT/validation.pkl" --validation --scaler-from "$REFT" --spib-prefix "$PREFIX" $CUDA \
    $([ "$HOLDOUT" = "1" ] && echo --hold-out-training)
  echo "=== validation.pkl -> $OUT ==="
else
  echo "=== training reference: $NAME / $RUN_ID ==="
  "$MM" run -p "$ENV" python "$MODULE/build_reference.py" \
    --config "$CFG" --spib-dir "$SPIB_DIR" --md-root "$MD_ROOT" \
    --out "$OUT/training.pkl" --spib-prefix "$PREFIX"
  echo "=== training.pkl -> $OUT ==="
fi
