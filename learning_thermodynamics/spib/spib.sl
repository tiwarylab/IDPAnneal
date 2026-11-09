#!/bin/bash
#SBATCH --job-name=spib
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=1-23:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# Train SPIB on the prepped config.ini. Submit from the SPIB output dir
# (the one holding config.ini + pca_labels/), so SPIB/ results land there.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; SENV=__SPIB_ENV__          # filled by run_spib.sh from shared/paths.sh
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot be used, before the hours of work below.
# Also catches no-GPU-visible, which would silently fall back to CPU.
PROBE="${IDPANNEAL_ROOT:-/beacon-projects/intrepid/IDPAnneal_v1}/shared/gpu_probe.sh"
if [ -f "$PROBE" ]; then
    . "$PROBE"
    # SPIB has its own environment, filled in above
    gpu_probe_or_exit "$MM" "$SENV" torch
fi
SPIB_SRC=__SPIB_SRC__
"$MM" run -p "$SENV" python "$SPIB_SRC/test_model_advanced.py" -config config.ini
echo "=== SPIB done ==="
