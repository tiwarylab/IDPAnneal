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
export MAMBA_ROOT_PREFIX=/beacon-projects/intrepid/conda_envs/micromamba
export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"; nvidia-smi
RUNFILE="${1:?pass the run.yaml path}"
/beacon-projects/intrepid/IDPAnneal_v1/learning_thermodynamics/tm/run_tm.sh "$RUNFILE"
echo "=== tm.sl done ==="
