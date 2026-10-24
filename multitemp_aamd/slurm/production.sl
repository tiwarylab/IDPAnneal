#!/bin/bash
#SBATCH --job-name=aamd_prod
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=1-23:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
#SBATCH --mail-type=ALL
# OpenMM equilibration + production for ONE center at ONE temperature.
# Reads system.{gro,top} from the parent rep_<i>/ dir. TEMP/PROD/EQUIL filled by setup.sh.
set -uo pipefail
export MAMBA_ROOT_PREFIX=/beacon-projects/intrepid/conda_envs/micromamba
export PATH="$MAMBA_ROOT_PREFIX/bin:$PATH"
eval "$($MAMBA_ROOT_PREFIX/bin/micromamba shell hook -s bash)"
micromamba activate __OMMENV__
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
cd "$SLURM_SUBMIT_DIR"
echo "Node: $(hostname)"; nvidia-smi

TEMP=__TEMP__; PROD=__PROD__; EQUIL=__EQUIL__

# link the prepped system from the parent rep dir
# link the force field from the parent rep (for the topology's relative #include)
for ff in ../*.ff; do [ -e "$ff" ] && ln -sf "$ff" "$(basename "$ff")"; done   # parent rep ff
ln -sf ../system.gro system.gro
ln -sf ../system.top system.top

# 1) equilibration: run it unless state0.chk already exists from a prior equil
if [ ! -f state0.chk ]; then
    echo "=== equilibration ${EQUIL} ns at ${TEMP} K ==="
    python run_equilibrate.py -f system -t "$EQUIL" -temp "$TEMP"
fi
# seed the production restart file from the equilibration end state if not present.
# (done unconditionally so production always has state_latest.chk, even when
#  state0.chk already existed from an earlier equilibration run.)
if [ ! -f state_latest.chk ]; then
    [ -f state0.chk ] || { echo "ERROR: equilibration did not produce state0.chk"; exit 1; }
    cp state0.chk state_latest.chk
    echo "seeded state_latest.chk from state0.chk"
fi

# 2) production with NaN auto-restart
MAX_RETRIES=10; attempt=0; NAN="Particle coordinate is NaN"
while [ ! -f simulation.finished ] && [ $attempt -lt $MAX_RETRIES ]; do
    attempt=$((attempt+1)); err="attempt_${attempt}.err"
    echo "=== production attempt $attempt/$MAX_RETRIES: $(date) ==="
    python run_production.py -f system -t "$PROD" -temp "$TEMP" \
        -restart_type checkpoint 2> >(tee "$err" >&2)
    code=$?
    [ -f simulation.finished ] && { echo "finished on attempt $attempt"; break; }
    if grep -q "$NAN" "$err"; then
        echo "NaN on attempt $attempt (code $code); restarting from state_latest.chk"; sleep 10; continue
    else
        echo "stopped for non-NaN reason (code $code); see $err"; exit $code
    fi
done
[ -f simulation.finished ] || { echo "did not finish after $attempt attempt(s)"; exit 1; }
