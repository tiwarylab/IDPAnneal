#!/bin/bash
#SBATCH --job-name=confpool
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH --gres=gpu:1
#SBATCH --ntasks=4
#SBATCH --mem=32gb
#SBATCH --time=24:00:00
#SBATCH --output=confpool_%j.log
# Normally submitted by: run_pool.sh <system.yaml> --run-id ID [stage] --submit
# which runs this from the run's conformation_pool/, so the relative log above
# lands there. It can also be run directly:
#   sbatch submit.sbatch <system.yaml> [colabfold|cgmd|all] [--run-id ID] [--force]
#   (then the log lands in your CWD; the --submit path is the tidy one).
# STANDARDIZE=1 / MINIMIZE=1 pass through the environment.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"   # per-job micromamba lockfile
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
export STANDARDIZE="${STANDARDIZE:-0}" MINIMIZE="${MINIMIZE:-0}"

# SLURM runs this from its spool dir, so BASH_SOURCE is useless. run_pool.sh
# --submit exports IDPANNEAL_ROOT; a manual sbatch is resolved from the submit dir.
if [ -n "${IDPANNEAL_ROOT:-}" ]; then
    FRAMEWORK="$IDPANNEAL_ROOT"
elif [ -f "${SLURM_SUBMIT_DIR:-}/conformation_pool_generation/run_pool.sh" ]; then
    FRAMEWORK="$SLURM_SUBMIT_DIR"
elif [ -f "${SLURM_SUBMIT_DIR:-}/run_pool.sh" ]; then
    FRAMEWORK="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
else
    echo "ERROR: cannot locate the framework. export IDPANNEAL_ROOT=<repo> before sbatch,"
    echo "       or use run_pool.sh --submit."; exit 1
fi
MODULE="$FRAMEWORK/conformation_pool_generation"
[ -f "$FRAMEWORK/shared/paths.sh" ] && . "$FRAMEWORK/shared/paths.sh"
echo "host: $(hostname)  job: ${SLURM_JOB_ID:-NA}"

# refuse a node whose GPU cannot create a CUDA context before the hours of work.
# CALVADOS runs on OpenMM/CUDA; the probe writes .bad_node and exits 90 on failure.
if [ -f "$FRAMEWORK/shared/gpu_probe.sh" ] && [ -d "$MODULE/tools/calvados/env" ]; then
    . "$FRAMEWORK/shared/gpu_probe.sh"
    gpu_probe_or_exit "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}" "$MODULE/tools/calvados/env" openmm
fi

bash "$MODULE/run_pool.sh" "$@"
echo "=== submit.sbatch done ==="
