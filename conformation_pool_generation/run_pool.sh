#!/bin/bash
# =============================================================================
# conformation_pool_generation / run_pool.sh
#
#   ./run_pool.sh <run.yaml> [stage] [--run-id ID] [--force]
#     stage   = colabfold | cgmd | all   (default: all)
#     --run-id ID   experiment id; 'auto' -> timestamp; default from run file or 'default'
#     --force       replace THIS stage's outputs if they already exist
#
#   Outputs: $RUNS/<system>/<run_id>/conformation_pool/
#     AF2_rMSA/<depth>/AF2sample.dcd + AF2sample_top.pdb
#     calvados/traj_AA.dcd          + top_AA.pdb
#
#   Env toggles: STANDARDIZE=1 (amber addH), MINIMIZE=1 (also minimize).
# =============================================================================
set -euo pipefail

MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing (copy shared/paths.sh.template)"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"

# tools live under this module (built by install.sh)
TOOLS="$MODULE/tools"
SIF="$TOOLS/colabfold/containers/colabfold.sif"
CFCACHE="$TOOLS/colabfold/cache"
CALV_ENV="$TOOLS/calvados/env"
CG2ALL_ENV="$TOOLS/cg2all/env"
SINGLE_IDR_SRC="$TOOLS/calvados/CALVADOS/examples/single_IDR"
HPSSS_ENV="$TOOLS/hpsss/env"
HPSSS_SRC="$MODULE/hps_ss"

HELPER="$MODULE/helper.py"
THIS_MODULE="conformation_pool"
RMSA_SUB=AF2_rMSA
CAL_SUB=calvados
HPSSS_SUB=hps_ss

STANDARDIZE="${STANDARDIZE:-0}"
MINIMIZE="${MINIMIZE:-0}"
MINFLAG=""; [ "$MINIMIZE" = "1" ] && MINFLAG="--minimize"

# ---- parse args: run.yaml, optional stage, --run-id, --force ----------------
RUN_YAML=""; STAGE="all"; CLI_RUN_ID=""; FORCE=0; SUBMIT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --force)  FORCE=1; shift ;;
    --submit) SUBMIT=1; shift ;;
    colabfold|cgmd|all) STAGE="$1"; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected arg: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: run_pool.sh <run.yaml> [colabfold|cgmd|all] [--run-id ID] [--force] [--submit]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $1"; exit 1; }

cfget () { micromamba run -p "$CALV_ENV" python -c "import yaml;print(yaml.safe_load(open('$1'))['$2'])"; }
FORCEFLAG=""; [ "$FORCE" = "1" ] && FORCEFLAG="--force"

# resolve system + cgmd + run_id, build run root
SPEC="$(micromamba run -p "$CALV_ENV" python "$HELPER" run-spec "$RUN_YAML")" || { echo "ERROR: run-spec failed (bad run file or env?)"; exit 1; }
[ -n "$SPEC" ] || { echo "ERROR: run-spec returned nothing for $RUN_YAML"; exit 1; }
FASTA="$(printf '%s' "$SPEC" | cut -f1)"
CGMD="$(printf '%s' "$SPEC" | cut -f2)"
NAME="$(printf '%s' "$SPEC" | cut -f3)"
RUN_ID="$(micromamba run -p "$CALV_ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
RUN_ROOT="$RUNS/$NAME/$RUN_ID"
BASE="$RUN_ROOT/$THIS_MODULE"
CF_YAML="$RUN_ROOT/config/colabfold.yaml"
CAL_YAML="$RUN_ROOT/config/calvados.yaml"
HPSSS_YAML="$RUN_ROOT/config/hpsss.yaml"
for c in "$CF_YAML" "$CAL_YAML" "$HPSSS_YAML"; do
  [ -f "$c" ] || { echo "ERROR: missing $c (initialise this run with init_run.sh)"; exit 1; }
done
record_config "$RUN_YAML" "$RUN_ROOT/run.used.yaml"
mkdir -p "$BASE/logs"
echo "=== system: $NAME  run_id: $RUN_ID  cgmd: ${CGMD:-<none>}  stage: $STAGE  force: $FORCE ==="
echo "    output: $BASE"

if [ "$SUBMIT" = "1" ]; then
  ( cd "$BASE" && sbatch --export=ALL,IDPANNEAL_ROOT="$FRAMEWORK" \
      "$MODULE/submit.sbatch" "$RUN_YAML" --run-id "$RUN_ID" "$STAGE" $FORCEFLAG )
  echo "=== conformation pool ($STAGE) submitted -> $BASE ==="
  echo "    log: $BASE/confpool_<jobid>.log"
  exit 0
fi

# ============================== COLABFOLD ====================================
run_colabfold () {
  mapfile -t DEPTHS < <(micromamba run -p "$CALV_ENV" python "$HELPER" run-msa-depths "$RUN_YAML")
  if [ "${#DEPTHS[@]}" -eq 0 ]; then
    echo "--- [colabfold] no msa_depths in run file -> SKIP ---"; return 0
  fi
  local af2root="$BASE/$RMSA_SUB"
  if [ "$(micromamba run -p "$CALV_ENV" python "$HELPER" check-collision "$af2root" $FORCEFLAG)" = "stop" ]; then return 0; fi
  echo "--- [colabfold] depths: ${DEPTHS[*]} ---"

  local NS NR NREL MSA MODEL DROP
  NS=$(cfget "$CF_YAML" num_seeds);     NR=$(cfget "$CF_YAML" num_recycle)
  NREL=$(cfget "$CF_YAML" num_relax);   MSA=$(cfget "$CF_YAML" msa_mode)
  MODEL=$(cfget "$CF_YAML" model_type); DROP=$(cfget "$CF_YAML" use_dropout)
  record_config "$CF_YAML" "$BASE/colabfold.used.yaml"
  local DROPFLAG=""; [ "$DROP" = "True" ] && DROPFLAG="--use-dropout"

  local A3M=""
  if [ "${#DEPTHS[@]}" -gt 1 ]; then
    local msadir="$af2root/_msa"; mkdir -p "$msadir"
    micromamba run -p "$CALV_ENV" python "$HELPER" make-colabfold-input "$FASTA" "$msadir" >/dev/null
    echo "    [msa] querying once for reuse across depths"
    apptainer run --nv -B "$CFCACHE":/cache -B "$af2root":/work "$SIF" \
      colabfold_batch --msa-only --msa-mode "$MSA" /work/_msa/${NAME}.fasta /work/_msa
    A3M="$msadir/${NAME}.a3m"
  fi

  local line ms mes tag raw
  for line in "${DEPTHS[@]}"; do
    read ms mes tag <<< "$line"
    raw="$af2root/$tag/raw"; mkdir -p "$raw"
    echo "--- [colabfold] depth $tag ---"
    if [ -n "$A3M" ]; then
      cp "$A3M" "$raw/${NAME}.a3m"
      apptainer run --nv -B "$CFCACHE":/cache -B "$af2root":/work "$SIF" \
        colabfold_batch --num-recycle "$NR" --model-type "$MODEL" \
          $DROPFLAG --max-seq "$ms" --max-extra-seq "$mes" \
          --num-seeds "$NS" --num-relax "$NREL" \
          /work/$tag/raw/${NAME}.a3m /work/$tag/raw
    else
      micromamba run -p "$CALV_ENV" python "$HELPER" make-colabfold-input "$FASTA" "$raw" >/dev/null
      apptainer run --nv -B "$CFCACHE":/cache -B "$af2root":/work "$SIF" \
        colabfold_batch --num-recycle "$NR" --msa-mode "$MSA" --model-type "$MODEL" \
          $DROPFLAG --max-seq "$ms" --max-extra-seq "$mes" \
          --num-seeds "$NS" --num-relax "$NREL" \
          /work/$tag/raw/${NAME}.fasta /work/$tag/raw
    fi
    micromamba run -p "$CG2ALL_ENV" python "$HELPER" af2-reshape "$raw" "$NAME" "$af2root/$tag"
    if [ "$STANDARDIZE" = "1" ]; then
      micromamba run -p "$CALV_ENV" python "$HELPER" amber-standardize \
        "$af2root/$tag/AF2sample.dcd" "$af2root/$tag/AF2sample_top.pdb" \
        "$af2root/$tag/AF2sample.dcd" "$af2root/$tag/AF2sample_top.pdb" $MINFLAG
    fi
  done
  micromamba run -p "$CALV_ENV" python "$HELPER" warn-downstream "$RUN_ROOT" "$THIS_MODULE"
}


run_hpsss () {
  local work="$BASE/$HPSSS_SUB"
  if [ "$(micromamba run -p "$CALV_ENV" python "$HELPER" check-collision "$work" $FORCEFLAG)" = "stop" ]; then return 0; fi
  echo "--- [cgmd:hps-ss] HPS-SS coarse-grained simulation (HOOMD v2) ---"
  mkdir -p "$work"
  # the generator reads a one-letter sequence file; write the run's FASTA sequence to one
  local seqfile="$work/sequence.dat"
  micromamba run -p "$CALV_ENV" python -c "
import sys
seq=''.join(l.strip() for l in open('$FASTA') if not l.startswith('>'))
open('$seqfile','w').write(seq+'\n')
"
  # CG simulation (HOOMD v2 env)
  micromamba run -p "$HPSSS_ENV" python "$HPSSS_SRC/run_hpsss.py" \
      --config "$HPSSS_YAML" --sequence "$seqfile" --out-dir "$work"

  echo "--- [cg2all] backmap CG -> all-atom ---"
  local DISCARD; DISCARD="$(micromamba run -p "$CALV_ENV" python -c "import yaml;print(int(yaml.safe_load(open('$HPSSS_YAML')).get('discard_first_nframes',0)))")"
  record_config "$HPSSS_YAML" "$BASE/hpsss.used.yaml"
  micromamba run -p "$CG2ALL_ENV" python "$HPSSS_SRC/backmap_hpsss.py" \
      --sequence "$seqfile" --dcd "$work/Production_dump.dcd" --out-dir "$work" --name hpsss \
      --discard "$DISCARD"
  micromamba run -p "$CG2ALL_ENV" convert_cg2all \
      -p "$work/hpsss_fixed_cg.pdb" -d "$work/hpsss_cg.dcd" \
      -o "$work/traj_AA.dcd" -opdb "$work/top_AA.pdb" \
      --cg CalphaBasedModel --device cpu
  micromamba run -p "$CG2ALL_ENV" python "$HELPER" finalize-cg2all "$work"
  if [ "$STANDARDIZE" = "1" ]; then
    micromamba run -p "$CALV_ENV" python "$HELPER" amber-standardize \
      "$work/traj_AA.dcd" "$work/top_AA.pdb" "$work/traj_AA.dcd" "$work/top_AA.pdb" $MINFLAG
  fi
  micromamba run -p "$CALV_ENV" python "$HELPER" warn-downstream "$RUN_ROOT" "$THIS_MODULE"
}

# ============================== CGMD =========================================
run_cgmd () {
  case "$CGMD" in
    "" )       echo "--- [cgmd] no engine set in run file -> SKIP ---"; return 0 ;;
    calvados ) run_calvados ;;
    hps-ss )   run_hpsss ;;
    * )        echo "ERROR: unknown cgmd '$CGMD' (use calvados or hps-ss)"; exit 2 ;;
  esac
}

run_calvados () {
  local work="$BASE/$CAL_SUB"
  if [ "$(micromamba run -p "$CALV_ENV" python "$HELPER" check-collision "$work" $FORCEFLAG)" = "stop" ]; then return 0; fi
  echo "--- [cgmd:calvados] CALVADOS2 CG simulation ---"
  micromamba run -p "$CALV_ENV" python "$HELPER" make-calvados-input "$FASTA" "$SINGLE_IDR_SRC" "$work" >/dev/null
  ( cd "$work" && micromamba run -p "$CALV_ENV" python prepare.py --name "$NAME" )
  micromamba run -p "$CALV_ENV" python "$HELPER" write-calvados-config "$work/$NAME/config.yaml" "$CAL_YAML" "$FASTA"
  ( cd "$work" && micromamba run -p "$CALV_ENV" python "$NAME/run.py" --path "$NAME" )
  local DISCARD; DISCARD=$(cfget "$CAL_YAML" discard_first_nframes)
  record_config "$CAL_YAML" "$BASE/calvados.used.yaml"
  micromamba run -p "$CALV_ENV" python "$HELPER" calvados-pre "$work/$NAME" "$NAME" "$DISCARD"

  echo "--- [cg2all] backmap CG -> all-atom ---"
  micromamba run -p "$CG2ALL_ENV" convert_cg2all \
      -p "$work/$NAME/${NAME}_fixed_cg.pdb" -d "$work/$NAME/${NAME}_cg.dcd" \
      -o "$work/traj_AA.dcd" -opdb "$work/top_AA.pdb" \
      --cg CalphaBasedModel --device cpu
  micromamba run -p "$CG2ALL_ENV" python "$HELPER" finalize-cg2all "$work"
  micromamba run -p "$CALV_ENV" python "$HELPER" clean-calvados "$work" "$NAME"
  if [ "$STANDARDIZE" = "1" ]; then
    micromamba run -p "$CALV_ENV" python "$HELPER" amber-standardize \
      "$work/traj_AA.dcd" "$work/top_AA.pdb" "$work/traj_AA.dcd" "$work/top_AA.pdb" $MINFLAG
  fi
  micromamba run -p "$CALV_ENV" python "$HELPER" warn-downstream "$RUN_ROOT" "$THIS_MODULE"
}

case "$STAGE" in
  colabfold) run_colabfold ;;
  cgmd)      run_cgmd ;;
  all)       run_colabfold; run_cgmd ;;
  *) echo "unknown stage: $STAGE"; exit 1 ;;
esac
echo "=== $NAME / $RUN_ID / $STAGE done ==="
