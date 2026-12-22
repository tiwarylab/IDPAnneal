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
# refuse a node whose GPU cannot create a context (shared/gpu_probe.sh)
. __SHAREDDIR__/gpu_probe.sh
gpu_probe_or_exit "$MM" "$OMMENV" openmm

TEMP=__TEMP__; PROD=__PROD__
# link the force field from the parent rep (for the topology's relative #include)
for ff in ../*.ff; do [ -e "$ff" ] && ln -sfn "$ff" "$(basename "$ff")"; done   # parent rep ff
REPDIR="$(cd .. && pwd)"; [ "$REPDIR" = "$PWD" ] && { echo "ERROR: self-link refused"; exit 1; }
for ff in "$REPDIR"/*.ff; do [ -e "$ff" ] && ln -sfn "$ff" "./$(basename "$ff")"; done
ln -sf "$REPDIR/system.gro" ./system.gro; ln -sf "$REPDIR/system.top" ./system.top

# production with NaN auto-restart, hardened for high-T blow-ups:
# broadened match; resample velocities after a NaN; roll back one checkpoint after 2.
MAX_RETRIES=10; attempt=0; nan_streak=0
NAN_RE='is nan|is inf|energy is (nan|inf)|particle (coordinate|position) is (nan|inf)|unstable'
while [ ! -f simulation.finished ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="attempt_${attempt}.err"
    MD_REASSIGN_VEL=$([ $nan_streak -ge 1 ] && echo 1 || echo 0); export MD_REASSIGN_VEL
    [ $nan_streak -ge 2 ] && [ -f state_backup.chk ] && { cp state_backup.chk state_latest.chk; echo "rolled back to state_backup.chk"; }
    echo "=== restart attempt $attempt/$MAX_RETRIES (nan_streak=$nan_streak): $(date) ==="
    export SAVE_WATER_DCD=__SAVE_WATER_DCD__ SAVE_WATER_DCD_NS=__WATER_DCD_NS__ SAVE_XML_STATE=__SAVE_XML_STATE__
    "$MM" run -p "$OMMENV" python __OMMDIR__/__PROD_SCRIPT__ -f system -t "$PROD" -temp "$TEMP" -restart_type checkpoint 2>"$err"; code=$?
    cat "$err" >&2
    [ -f simulation.finished ] && break
    if grep -qiE "$NAN_RE" "$err"; then
        nan_streak=$((nan_streak+1)); sleep 10; continue
    elif grep -qE "CUDA_ERROR_LAUNCH_FAILED|unspecified launch failure" "$err"; then
        # high-T cuPotential CUDA abort (non-NaN): re-probe GPU, restart resampled (deterministic, needs resample)
        if ( gpu_probe_or_exit "$MM" "$OMMENV" openmm ); then
            [ -s state_latest.chk ] || { echo "CUDA abort (code $code) but state_latest.chk missing; cannot restart"; exit $code; }
            nan_streak=$((nan_streak+1)); echo "CUDA launch failure on attempt $attempt (code $code); GPU ok; restarting from state_latest.chk"; sleep 10; continue
        else
            echo "CUDA launch failure (code $code) and GPU re-probe FAILED; bailing (exit 90)"; exit 90
        fi
    else
        exit $code
    fi
done
[ -f simulation.finished ] || { echo "did not finish after $attempt attempt(s)"; exit 1; }
