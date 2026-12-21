#!/bin/bash
#SBATCH --job-name=aamd_ext
#SBATCH --requeue
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --exclude=ihccs418,ihccs427   # bad L40S GPUs (remove when fixed)
#SBATCH --time=__EXTWALLTIME__
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
#SBATCH --mail-type=ALL
# Extension pass: continue ONE center at ONE temperature to the longer
# extend_ns target. run_production.py counts the steps already done and
# runs only the remainder, into the same trajectory files.
# Reads system.{gro,top} from the parent rep_<i>/ dir. TEMP/PROD/EQUIL filled by setup.sh.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; OMMENV=__OMMENV__          # filled by setup.sh from shared/paths.sh
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot create a context (shared/gpu_probe.sh)
. __SHAREDDIR__/gpu_probe.sh
gpu_probe_or_exit "$MM" "$OMMENV" openmm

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

TEMP=__TEMP__; PROD=__EXTEND__; EQUIL=__EQUIL__

# link the prepped system from the parent rep dir
# link system + force field from the parent rep (absolute paths; never self-link).
REPDIR="$(cd .. && pwd)"
[ "$REPDIR" = "$PWD" ] && { echo "ERROR: refusing to link onto self ($PWD)"; exit 1; }
for ff in "$REPDIR"/*.ff; do [ -e "$ff" ] && ln -sfn "$ff" "./$(basename "$ff")"; done
ln -sf "$REPDIR/system.gro" ./system.gro
ln -sf "$REPDIR/system.top" ./system.top
[ -s system.gro ] && [ -s system.top ] || { echo "ERROR: system.{gro,top} missing/empty in $REPDIR (run prep)"; exit 1; }

# 1) equilibration: run it unless state0.chk already exists from a prior equil
if [ ! -f state0.chk ]; then
    echo "=== equilibration ${EQUIL} ns at ${TEMP} K ==="
    "$MM" run -p "$OMMENV" python __OMMDIR__/__EQUIL_SCRIPT__ -f system -t "$EQUIL" -temp "$TEMP"
fi
# seed the production restart file from the equilibration end state if not present.
# (done unconditionally so production always has state_latest.chk, even when
#  state0.chk already existed from an earlier equilibration run.)
if [ ! -f state_latest.chk ]; then
    [ -f state0.chk ] || { echo "ERROR: equilibration did not produce state0.chk"; exit 1; }
    cp state0.chk state_latest.chk
    echo "seeded state_latest.chk from state0.chk"
fi

# 2) production with NaN auto-restart, hardened for high-T blow-ups:
#    broadened match; resample velocities after a NaN; roll back one checkpoint after 2.
MAX_RETRIES=10; attempt=0; nan_streak=0
NAN_RE='is nan|is inf|energy is (nan|inf)|particle (coordinate|position) is (nan|inf)|unstable'
while [ ! -f __EXTMARK__ ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="ext_attempt_${attempt}.err"
    MD_REASSIGN_VEL=$([ $nan_streak -ge 1 ] && echo 1 || echo 0); export MD_REASSIGN_VEL
    [ $nan_streak -ge 2 ] && [ -f state_backup.chk ] && { cp state_backup.chk state_latest.chk; echo "rolled back to state_backup.chk"; }
    echo "=== production attempt $attempt/$MAX_RETRIES (nan_streak=$nan_streak): $(date) ==="
    export SAVE_WATER_DCD=__SAVE_WATER_DCD__ SAVE_WATER_DCD_NS=__WATER_DCD_NS__ SAVE_XML_STATE=__SAVE_XML_STATE__
    "$MM" run -p "$OMMENV" python __OMMDIR__/__PROD_SCRIPT__ -f system -t "$PROD" -temp "$TEMP" \
        -restart_type checkpoint --finished-marker __EXTMARK__ 2> >(tee "$err" >&2)
    code=$?
    [ -f __EXTMARK__ ] && { echo "finished on attempt $attempt"; break; }
    if grep -qiE "$NAN_RE" "$err"; then
        nan_streak=$((nan_streak+1)); echo "NaN/Inf on attempt $attempt (code $code, streak $nan_streak); restarting"; sleep 10; continue
    elif grep -qE "CUDA_ERROR_LAUNCH_FAILED|unspecified launch failure" "$err"; then
        # high-T cuPotential CUDA abort (non-NaN): re-probe GPU, restart resampled (deterministic, needs resample)
        if ( gpu_probe_or_exit "$MM" "$OMMENV" openmm ); then
            [ -s state_latest.chk ] || { echo "CUDA abort on attempt $attempt (code $code) but state_latest.chk missing; cannot restart"; exit $code; }
            nan_streak=$((nan_streak+1)); echo "CUDA launch failure on attempt $attempt (code $code); GPU ok; restarting from state_latest.chk"; sleep 10; continue
        else
            echo "CUDA launch failure on attempt $attempt (code $code) and GPU re-probe FAILED; bailing (exit 90)"; exit 90
        fi
    else
        echo "stopped for non-NaN reason (code $code); see $err"; exit $code
    fi
done
[ -f __EXTMARK__ ] || { echo "did not finish after $attempt attempt(s)"; exit 1; }
