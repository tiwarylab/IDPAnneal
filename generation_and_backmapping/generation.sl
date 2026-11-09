#!/bin/bash
#SBATCH --job-name=tm_gen
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --exclude=ihccs418,ihccs427   # bad L40S GPUs (remove when fixed)
#SBATCH --time=0-11:59:59
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
# TM generation + backmapping. Sampling uses the GPU; reference build + backmap
# are CPU but run here too for a single-job pipeline. Pass run.yaml as $1.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
export PYTHONUNBUFFERED=1
# locate this module's run script relative to the submitted template copy, or via
# IDPANNEAL_ROOT if exported; run_generation.sh sources shared/paths.sh.
GEN_DIR="${IDPANNEAL_ROOT:+$IDPANNEAL_ROOT/generation_and_backmapping}"
GEN_DIR="${GEN_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot be used, before the hours of work below.
# Also catches no-GPU-visible, which would silently fall back to CPU.
PROBE="${IDPANNEAL_ROOT:-/beacon-projects/intrepid/IDPAnneal_v1}/shared/gpu_probe.sh"
if [ -f "$PROBE" ]; then
    . "$PROBE"
    . "${IDPANNEAL_ROOT:-/beacon-projects/intrepid/IDPAnneal_v1}/shared/paths.sh"
    gpu_probe_or_exit "$MAMBA_BIN" \
        "${IDPANNEAL_ROOT:-/beacon-projects/intrepid/IDPAnneal_v1}/learning_thermodynamics/tools/idp-env" torch
fi
RUNFILE="${1:?pass run.yaml}"
shift
bash "$GEN_DIR/run_generation.sh" "$RUNFILE" "$@"
echo "=== generation.sl done ==="
