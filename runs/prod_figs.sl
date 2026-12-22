#!/bin/bash
#SBATCH --job-name=prodfig
#SBATCH --partition=beacon
#SBATCH --qos=medium
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64gb
#SBATCH --time=0-06:00:00
#SBATCH --output=slurm_prodfig_%j.out
#SBATCH --error=slurm_prodfig_%j.err
set -uo pipefail
RUN="$1"; LABEL="$2"
FW=/beacon-projects/intrepid/IDPAnneal_v1
source "$FW/shared/paths.sh"; MM="$MAMBA_BIN"
ENV="$FW/learning_thermodynamics/tools/idp-env"
TMPKG="$FW/learning_thermodynamics/tm/thermodynamic-maps"
export PYTHONPATH="$TMPKG/src"; export TM_PKG_DIR="$TMPKG"
GEN="$RUN/generation_and_backmapping"; PD="$GEN/tmax15prod"
ln -sfn "$GEN/training.pkl" "$PD/training.pkl"
ln -sfn "$GEN/validation.pkl" "$PD/validation.pkl"
echo "=== validation_figs $LABEL (100k, 13 temps, vs 750ns MD) ==="
"$MM" run -p "$ENV" python "$FW/validation/validation_figs.py" \
  --gen-dir "$PD" --label "$LABEL" --seeds "0,42,123" \
  --validation-pkl validation.pkl --first-resid 1
echo "=== DONE -> $PD/validation_figs ==="
