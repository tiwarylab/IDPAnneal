#!/bin/bash
#SBATCH --job-name=spib
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=0-7:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# Train SPIB on the prepped config.ini. Submit from the SPIB output dir
# (the one holding config.ini + pca_labels/), so SPIB/ results land there.
set -uo pipefail
export MAMBA_ROOT_PREFIX=/beacon-projects/intrepid/conda_envs/micromamba
export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
SENV=__SPIB_ENV__
micromamba activate "$SENV"
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi
SPIB_SRC=__SPIB_SRC__
python "$SPIB_SRC/test_model_advanced.py" -config config.ini
echo "=== SPIB done ==="
