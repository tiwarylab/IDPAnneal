#!/bin/bash
#SBATCH --job-name=aamd_restart
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=__WALLTIME__
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
#SBATCH --mail-type=ALL
# Resume production from state_latest.chk (NaN auto-restart). TEMP/PROD filled by setup.sh.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; OMMENV=__OMMENV__          # filled by setup.sh from shared/paths.sh

ENGINE=__ENGINE__
PROD_SCRIPT=__PROD_SCRIPT__; EQUIL_SCRIPT=__EQUIL_SCRIPT__
# cuPotential plugin preflight (the GPU/CUDA context is already checked above).
# A missing plugin is a config problem, not a bad node, so do NOT write .bad_node.
if [ "$ENGINE" = "cupotential" ]; then
    "$MM" run -p "$OMMENV" python -c "import nv_openmm_plugin" 2>/dev/null || {
        echo "ERROR: cuPotential plugin not available in $OMMENV."
        echo "       Set 'engine: stock' in config/sim.yaml and re-run setup.sh."
        exit 1
    }
fi
# engine lock: nv and stock checkpoints are not interchangeable
if [ -f .engine ]; then
    [ "$(cat .engine)" = "$ENGINE" ] || { echo "ERROR: cell started with engine $(cat .engine), now $ENGINE; keep the same engine or start fresh."; exit 1; }
else
    echo "$ENGINE" > .engine
fi
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi

TEMP=__TEMP__; PROD=__PROD__
# link the force field from the parent rep (for the topology's relative #include)
for ff in ../*.ff; do [ -e "$ff" ] && ln -sfn "$ff" "$(basename "$ff")"; done   # parent rep ff
REPDIR="$(cd .. && pwd)"; [ "$REPDIR" = "$PWD" ] && { echo "ERROR: self-link refused"; exit 1; }
for ff in "$REPDIR"/*.ff; do [ -e "$ff" ] && ln -sfn "$ff" "./$(basename "$ff")"; done
ln -sf "$REPDIR/system.gro" ./system.gro; ln -sf "$REPDIR/system.top" ./system.top
MAX_RETRIES=10; attempt=0; NAN="is NaN"
while [ ! -f simulation.finished ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="attempt_${attempt}.err"
    echo "=== restart attempt $attempt/$MAX_RETRIES: $(date) ==="
    export SAVE_WATER_DCD=__SAVE_WATER_DCD__ SAVE_WATER_DCD_NS=__WATER_DCD_NS__ SAVE_XML_STATE=__SAVE_XML_STATE__
    "$MM" run -p "$OMMENV" python __OMMDIR__/__PROD_SCRIPT__ -f system -t "$PROD" -temp "$TEMP" -restart_type checkpoint 2> >(tee "$err" >&2)
    code=$?
    [ -f simulation.finished ] && break
    if grep -q "$NAN" "$err"; then sleep 10; continue; else exit $code; fi
done
