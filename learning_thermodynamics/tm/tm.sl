#!/bin/bash
#SBATCH --job-name=tm_train
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=0-12:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# ThermoMaps training on the SPIB IB-space representations. Submit with the run
# file path as $1 (passed through to run_tm.sh).
set -uo pipefail
export PYTHONUNBUFFERED=1
# locate this stage's run script relative to the submitted template copy, or via
# IDPANNEAL_ROOT if the submitter exported it; run_tm.sh sources shared/paths.sh.
TM_DIR="${IDPANNEAL_ROOT:+$IDPANNEAL_ROOT/learning_thermodynamics/tm}"
TM_DIR="${TM_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"; nvidia-smi
RUNFILE="${1:?pass the run.yaml path}"
bash "$TM_DIR/run_tm.sh" "$RUNFILE"
echo "=== tm.sl done ==="
