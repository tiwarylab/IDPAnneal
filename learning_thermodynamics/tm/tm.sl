#!/bin/bash
#SBATCH --job-name=tm_train
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --exclude=ihccs418,ihccs427   # bad L40S GPUs (remove when fixed)
#SBATCH --time=0-12:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# ThermoMaps training on the SPIB IB-space representations. Submit with the run
# file path as $1, plus any further args (all passed to run_tm.sh).
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
export PYTHONUNBUFFERED=1
# locate this stage's run script relative to the submitted template copy, or via
# IDPANNEAL_ROOT if the submitter exported it; run_tm.sh sources shared/paths.sh.
TM_DIR="${IDPANNEAL_ROOT:+$IDPANNEAL_ROOT/learning_thermodynamics/tm}"
TM_DIR="${TM_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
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
[ $# -ge 1 ] || { echo "pass the run.yaml path (plus any --run-id)"; exit 1; }
bash "$TM_DIR/run_tm.sh" "$@"
echo "=== tm.sl done ==="
