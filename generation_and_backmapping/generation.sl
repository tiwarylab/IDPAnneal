#!/bin/bash
#SBATCH --job-name=tm_gen
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=0-11:59:59
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
# TM sampling (GPU). run_generation.sh exports IDPANNEAL_ROOT and passes the
# run.yaml (plus --run-id / --seeds) as "$@", re-invoked inline here.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"   # per-job micromamba lockfile
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
export PYTHONUNBUFFERED=1
: "${IDPANNEAL_ROOT:?set IDPANNEAL_ROOT (run_generation.sh exports it on submit)}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot create a context before sampling.
PROBE="$IDPANNEAL_ROOT/shared/gpu_probe.sh"
if [ -f "$PROBE" ]; then
    . "$PROBE"
    . "$IDPANNEAL_ROOT/shared/paths.sh"
    gpu_probe_or_exit "$MAMBA_BIN" "$IDPANNEAL_ROOT/learning_thermodynamics/tools/idp-env" torch
fi

[ $# -ge 1 ] || { echo "pass the run.yaml path (plus any --run-id / --seeds)"; exit 1; }
bash "$IDPANNEAL_ROOT/generation_and_backmapping/run_generation.sh" "$@"
echo "=== generation.sl done ==="
