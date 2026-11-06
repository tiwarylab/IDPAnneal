#!/bin/bash
# generation_and_backmapping/run_generation.sh
#   ./run_generation.sh <run.yaml> [--run-id ID] [--seeds "0 42"] [--reference-only]
#                       [--skip-reference] [--emit-structures] [--submit]
# Pipeline: build training.pkl (MD+SPIB reference) -> TM-sample per seed ->
# latent-NN backmap per seed -> idpanneal_<seed>.pkl (format 2).
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
LT="$FRAMEWORK/learning_thermodynamics"
ENV="$LT/tools/idp-env"                      # single combined env (torch + mdtraj + ...)
TMPKG="$LT/tm/thermodynamic-maps"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"
CFG="$MODULE/config/generation.yaml"
ensure_config "$CFG"

RUN_YAML=""; CLI_RUN_ID=""; SKIP_REF=0; EMIT=""; SUBMIT=0; CLI_SEEDS=""; REF_ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --skip-reference) SKIP_REF=1; shift ;;
    --emit-structures) EMIT="--emit-structures"; shift ;;
    --submit) SUBMIT=1; shift ;;
    --seeds) CLI_SEEDS="$(echo "$2" | tr ',' ' ')"; shift 2 ;;
    --reference-only) REF_ONLY=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_generation.sh <run.yaml> [--run-id ID] [--seeds \"0 42\"] [--reference-only] [--skip-reference] [--emit-structures] [--submit]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
read FASTA CGMD NAME < <("$MM" run -p "$ENV" python "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
BASE="$RUNS/$NAME/$RUN_ID"
SPIB_DIR="$BASE/learning_thermodynamics/spib"
MD_ROOT="$BASE/multitemp_aamd"
OUT="$BASE/generation_and_backmapping"
mkdir -p "$OUT"
record_config "$CFG" "$OUT/generation.used.yaml"
record_config "$RUN_YAML" "$BASE/run.used.yaml"

if [ "$SUBMIT" = "1" ]; then
  # generation.sl re-invokes this script inside the job; forward the flags but
  # NOT --submit, so the in-job call runs inline instead of submitting again.
  SKIPFLAG=""; [ "$SKIP_REF" = "1" ] && SKIPFLAG="--skip-reference"
  SEEDFLAG=""; [ -n "$CLI_SEEDS" ] && SEEDFLAG="--seeds \"$CLI_SEEDS\""
  REFFLAG="";  [ "$REF_ONLY" = "1" ] && REFFLAG="--reference-only"
  ( cd "$OUT" && eval sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" \
      "$MODULE/generation.sl" "$RUN_YAML" --run-id "$RUN_ID" $SKIPFLAG $SEEDFLAG $REFFLAG $EMIT )
  echo "=== generation submitted; results -> $OUT ==="
  echo "    log: $OUT/slurm.out"
  exit 0
fi
echo "=== generation+backmapping: $NAME / $RUN_ID ==="

y () { "$MM" run -p "$ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG')).get('$1','');print(v if not isinstance(v,list) else ' '.join(map(str,v)))"; }
REF="$OUT/training.pkl"

# 1) reference (training.pkl) -- MD + SPIB
if [ "$SKIP_REF" = "0" ]; then
  "$MM" run -p "$ENV" python "$MODULE/build_reference.py" \
    --config "$CFG" --spib-dir "$SPIB_DIR" --md-root "$MD_ROOT" --out "$REF"
else
  echo "[skip] reference build (using existing $REF)"
fi

if [ "$REF_ONLY" = "1" ]; then
  echo "=== reference only -> $REF ==="
  echo "    now submit the seeds, e.g.:  --seeds 0 --skip-reference --submit"
  exit 0
fi

# 2+3) per seed: sample then backmap
SEEDS="$(y seeds)"; [ -n "$SEEDS" ] || SEEDS=42
[ -n "$CLI_SEEDS" ] && SEEDS="$CLI_SEEDS"     # --seeds wins over the config
echo "    seeds: $SEEDS"
NSAMP="$(y num_samples)"; SBS="$(y sample_batch_size)"; CS="$(y control_strength)"
STEMPS="$(y sample_temperatures)"; SPRESS="$(y sample_pressures)"
# default sample temps = the SPIB/MD training temps (from tm_manifest) if not set
if [ -z "$STEMPS" ]; then
  STEMPS="$("$MM" run -p "$ENV" python -c "import json;d=json.load(open('$SPIB_DIR/tm_manifest.json'));print(' '.join(str(t) for t in sorted(set(e['temp'] for e in d['trajectories']))))")"
fi
export PYTHONPATH="$TMPKG/src"
export TM_PKG_DIR="$TMPKG"
for SEED in $SEEDS; do
  echo "--- seed $SEED ---"
  # each trained seed has its own model dir; sample_tm.py then seeds its RNG
  # from that model's metadata, so training and sampling seeds stay locked
  TM_DIR="$BASE/learning_thermodynamics/tm_seed${SEED}"
  [ -d "$TM_DIR" ] || { echo "ERROR: no trained model at $TM_DIR (run TM with --seed $SEED)"; exit 1; }
  SAMP="$OUT/samples_seed${SEED}"
  "$MM" run -p "$ENV" python "$MODULE/sample_tm.py" \
    --metadata "$TM_DIR/outputs/training/run_metadata.pt" \
    --model-dir "$TM_DIR/models" \
    --sample-temperatures $STEMPS --sample-pressures $SPRESS \
    --num-samples "$NSAMP" --sample-batch-size "$SBS" --control-strength "$CS" \
    --output-dir "$SAMP"
  "$MM" run -p "$ENV" python "$MODULE/backmap.py" \
    --config "$CFG" --samples-dir "$SAMP" --reference "$REF" \
    --metadata "$TM_DIR/outputs/training/run_metadata.pt" \
    --out "$OUT/idpanneal_${SEED}.pkl" $EMIT \
    --structures-dir "$OUT/backmapped_structures_seed${SEED}"
done
echo "=== done -> $OUT (training.pkl + idpanneal_<seed>.pkl) ==="
