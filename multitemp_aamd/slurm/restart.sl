#!/bin/bash
#SBATCH --job-name=aamd_restart
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=1-23:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
#SBATCH --mail-type=ALL
# Resume production from state_latest.chk (NaN auto-restart). TEMP/PROD filled by setup.sh.
set -uo pipefail
export MAMBA_ROOT_PREFIX=/beacon-projects/intrepid/conda_envs/micromamba
export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
micromamba activate __OMMENV__
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi

TEMP=__TEMP__; PROD=__PROD__
# link the force field from the parent rep (for the topology's relative #include)
for ff in ../*.ff; do [ -e "$ff" ] && ln -sf "$ff" "$(basename "$ff")"; done   # parent rep ff
REPDIR="$(cd .. && pwd)"; [ "$REPDIR" = "$PWD" ] && { echo "ERROR: self-link refused"; exit 1; }
for ff in "$REPDIR"/*.ff; do [ -e "$ff" ] && ln -sf "$ff" "./$(basename "$ff")"; done
ln -sf "$REPDIR/system.gro" ./system.gro; ln -sf "$REPDIR/system.top" ./system.top
MAX_RETRIES=10; attempt=0; NAN="Particle coordinate is NaN"
while [ ! -f simulation.finished ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="attempt_${attempt}.err"
    echo "=== restart attempt $attempt/$MAX_RETRIES: $(date) ==="
    python __OMMDIR__/run_production.py -f system -t "$PROD" -temp "$TEMP" -restart_type checkpoint 2> >(tee "$err" >&2)
    code=$?
    [ -f simulation.finished ] && break
    if grep -q "$NAN" "$err"; then sleep 10; continue; else exit $code; fi
done
