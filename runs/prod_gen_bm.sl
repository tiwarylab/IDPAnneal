#!/bin/bash
#SBATCH --job-name=prod15
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH --mem=64gb
#SBATCH --time=12:00:00
#SBATCH --output=slurm_prod_%j.out
#SBATCH --error=slurm_prod_%j.err
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"; trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
RUN="$1"; SEED="$2"; NSAMP=100000
TEMPS="280 290 300 310 320 330 340 360 380 400 420 440 460"
FW=/beacon-projects/intrepid/IDPAnneal_v1
source "$FW/shared/paths.sh"; MM="$MAMBA_BIN"
LT="$FW/learning_thermodynamics"; ENV="$LT/tools/idp-env"
TMPKG="$LT/tm/thermodynamic-maps"; GMODULE="$FW/generation_and_backmapping"
GEN="$RUN/generation_and_backmapping"; GCFG="$RUN/config/generation.yaml"
REF="$GEN/training.pkl"
TM_DIR="$RUN/learning_thermodynamics/tm_tmax15_seed${SEED}"
META="$TM_DIR/outputs/training/run_metadata.pt"
PD="$GEN/tmax15prod"; mkdir -p "$PD"
SAMP="$GEN/samples_tmax15prod_seed${SEED}"; mkdir -p "$SAMP"
echo "Node: $(hostname)"; nvidia-smi
PROBE="$FW/shared/gpu_probe.sh"; [ -f "$PROBE" ] && { . "$PROBE"; gpu_probe_or_exit "$MM" "$ENV" torch; }
[ -f "$META" ] || { echo "ERROR: no TM model $META"; exit 1; }
[ -f "$REF" ]  || { echo "ERROR: no training.pkl"; exit 1; }
gy () { "$MM" run -p "$ENV" python -c "import yaml;v=yaml.safe_load(open('$GCFG')).get('$1','');print(v if not isinstance(v,list) else ' '.join(map(str,v)))"; }
SBS="$(gy sample_batch_size)"; CS="$(gy control_strength)"
export PYTHONPATH="$TMPKG/src"; export TM_PKG_DIR="$TMPKG"
echo "=== [gen] $RUN seed=$SEED  100k x 13 temps ==="
"$MM" run -p "$ENV" python "$GMODULE/sample_tm.py" \
  --metadata "$META" --model-dir "$TM_DIR/models" \
  --sample-temperatures $TEMPS --sample-pressures 0 \
  --num-samples "$NSAMP" --sample-batch-size "$SBS" --control-strength "$CS" \
  --output-dir "$SAMP" || { echo "!! gen failed"; exit 1; }
echo "=== [backmap] seed=$SEED ==="
"$MM" run -p "$ENV" python "$GMODULE/backmap.py" \
  --config "$GCFG" --samples-dir "$SAMP" --reference "$REF" --metadata "$META" \
  --out "$PD/idpanneal_${SEED}.pkl" \
  --structures-dir "$PD/backmapped_structures_seed${SEED}" || { echo "!! backmap failed"; exit 1; }
echo "=== DONE $RUN seed=$SEED ==="
