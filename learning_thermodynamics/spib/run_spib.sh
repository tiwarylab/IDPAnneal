#!/bin/bash
# spib/run_spib.sh
#   ./run_spib.sh <run.yaml> [--run-id ID] [--prep-only] [--no-analysis] [--screen-beta]
# Prepares shared SPIB inputs (PCA-KMeans labels + tm_manifest.json), lays out one
# screening_dt/dt_<N>/ per lag from the run's spib.yaml, then submits one GPU job
# that trains and analyses each lag in turn and writes screening_dt/summary.txt.
# Nothing is promoted automatically; choose a lag with promote_spib.sh.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")/.." && pwd)"            # learning_thermodynamics/
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
AENV="$MODULE/tools/idp-env"      # prep + analysis (CPU) use idp-env
SENV="$MODULE/tools/idp-env"      # SPIB training env (filled into spib.sl)
SPIB_SRC="$MODULE/spib/spib_src"
PREP="$MODULE/spib/prep_spib.py"
ANALYZE="$MODULE/spib/analyze_spib.py"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"

RUN_YAML=""; CLI_RUN_ID=""; PREP_ONLY=0; DO_ANALYSIS=1; SCREEN_BETA=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --prep-only) PREP_ONLY=1; shift ;;
    --no-analysis) DO_ANALYSIS=0; shift ;;
    --screen-beta) SCREEN_BETA=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_spib.sh <run.yaml> [--run-id ID] [--prep-only] [--no-analysis] [--screen-beta]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

SPEC="$("$MM" run -p "$AENV" python "$HELPER" run-spec "$RUN_YAML")"
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$("$MM" run -p "$AENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
CFG="$RUNS/$NAME/$RUN_ID/config/spib.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
# feature backend: amino (default) or another producer (e.g. writhe), chosen by
# 'features' (+ optional explicit 'feature_dir') in spib.yaml. AMINO_DIR keeps its
# name for the calls below but now points at the chosen producer's output dir.
FEATURES="$("$MM" run -p "$AENV" python -c "import yaml;print(yaml.safe_load(open('$CFG')).get('features','amino'))")"
AMINO_DIR="$("$MM" run -p "$AENV" python -c "import yaml;print(yaml.safe_load(open('$CFG')).get('feature_dir','') or '')")"
[ -n "$AMINO_DIR" ] || AMINO_DIR="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/$FEATURES"
OUT="$RUNS/$NAME/$RUN_ID/learning_thermodynamics/spib"
[ -d "$AMINO_DIR" ] || { echo "ERROR: no '$FEATURES' features at $AMINO_DIR (run the $FEATURES stage first)"; exit 1; }
echo "    feature backend: $FEATURES  (producer: $AMINO_DIR)"
mkdir -p "$OUT"
record_config "$CFG" "$OUT/spib.used.yaml"
record_config "$RUN_YAML" "$RUNS/$NAME/$RUN_ID/run.used.yaml"
echo "=== SPIB: $NAME / $RUN_ID ==="

# shared prep: labels + base config.ini + tm_manifest.json
"$MM" run -p "$AENV" python "$PREP" --config "$CFG" --amino-dir "$AMINO_DIR" --out-dir "$OUT"
[ "$PREP_ONLY" = "1" ] && { echo "prep-only: labels + config.ini + tm_manifest ready in $OUT"; exit 0; }

# lag (and beta) lists come from the run's spib.yaml
readlist () {   # $1 = key under spib:
  "$MM" run -p "$AENV" python -c \
    "import yaml,json;v=yaml.safe_load(open('$CFG'))['spib']['$1'];print(' '.join(str(x) for x in json.loads(str(v))))"
}
DTS="$(readlist dt)"
[ -n "$DTS" ] || { echo "ERROR: no spib.dt list in $CFG"; exit 1; }
echo "    screening lags (frames): $DTS"
for N in $DTS; do
  ddir="$OUT/screening_dt/dt_$N"
  mkdir -p "$ddir"
  "$MM" run -p "$AENV" python "$PREP" --config "$CFG" --amino-dir "$AMINO_DIR" \
      --out-dir "$ddir" --dt "$N" --labels-from "$OUT/pca_labels"
  record_config "$CFG" "$ddir/spib.used.yaml"
done

DO_BETA=0
if [ "$SCREEN_BETA" = "1" ]; then
  BETAS="$(readlist beta)"; LAG0="$(echo $DTS | awk '{print $1}')"
  echo "    screening betas at lag $LAG0: $BETAS"
  for B in $BETAS; do
    bdir="$OUT/screening_beta/beta_$B"
    mkdir -p "$bdir"
    "$MM" run -p "$AENV" python "$PREP" --config "$CFG" --amino-dir "$AMINO_DIR" \
        --out-dir "$bdir" --dt "$LAG0" --beta "$B" --labels-from "$OUT/pca_labels"
    record_config "$CFG" "$bdir/spib.used.yaml"
  done
  DO_BETA=1
fi

# one GPU job trains + analyses each screening dir in turn and writes summary.txt
sed -e "s|__MM__|$MM|g" -e "s|__SPIB_ENV__|$SENV|g" -e "s|__SPIB_SRC__|$SPIB_SRC|g" \
    -e "s|__ANALYZE__|$ANALYZE|g" -e "s|__DO_ANALYSIS__|$DO_ANALYSIS|g" \
    -e "s|__DO_BETA__|$DO_BETA|g" -e "s|__OUT__|$OUT|g" \
    "$MODULE/spib/spib.sl" > "$OUT/spib.sl"
( cd "$OUT" && sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" spib.sl )
echo "=== SPIB screening submitted; results -> $OUT/screening_dt/dt_*/ ==="
echo "When it finishes, read $OUT/screening_dt/summary.txt, then promote one lag:"
echo "  $MODULE/spib/promote_spib.sh $RUN_YAML --run-id $RUN_ID --from screening_dt/dt_<N>"
