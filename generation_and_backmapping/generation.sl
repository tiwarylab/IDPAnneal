#!/bin/bash
#SBATCH --job-name=tm_gen
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=0-11:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# TM generation + backmapping. Sampling uses the GPU; reference build + backmap
# are CPU but run here too for a single-job pipeline. Pass run.yaml as $1.
set -uo pipefail
export MAMBA_ROOT_PREFIX=/beacon-projects/intrepid/conda_envs/micromamba
export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"; nvidia-smi
RUNFILE="${1:?pass run.yaml}"
shift
/beacon-projects/intrepid/IDPAnneal_v1/generation_and_backmapping/run_generation.sh "$RUNFILE" "$@"
echo "=== generation.sl done ==="
