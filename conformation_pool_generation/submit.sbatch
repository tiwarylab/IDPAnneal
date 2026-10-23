#!/bin/bash
#SBATCH --job-name=confpool
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --ntasks=4
#SBATCH --mem=32gb
#SBATCH --time=24:00:00
#SBATCH --output=confpool_%j.log
# sbatch submit.sbatch <run.yaml> [colabfold|cgmd|all] [--run-id ID] [--force]
# STANDARDIZE=1 / MINIMIZE=1 pass through the environment.
set -euo pipefail
MODULE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export STANDARDIZE="${STANDARDIZE:-0}" MINIMIZE="${MINIMIZE:-0}"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-NA}"
bash "$MODULE/run_module.sh" "$@"
