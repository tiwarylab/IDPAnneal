#!/bin/bash
#SBATCH --job-name=aamd_prep
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=16gb
#SBATCH --time=04:00:00
#SBATCH --array=0-__NMAX__
#SBATCH --output=prep_%A_%a.out
#SBATCH --error=prep_%A_%a.err
# GROMACS system prep, one center per array task (CPU; no GPU needed).
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -euo pipefail
OUT="__OUT__"; MODULE="__MODULE__"; MM="__MM__"; GMXENV="__GMXENV__"
FFDIR="__FFDIR__"; MDPDIR="__MDPDIR__"
FF="__FF__"; WATER="__WATER__"; WATERG="__WATERG__"; SALT="__SALT__"; BOXD="__BOXD__"
FFSEL="__FFSEL__"; WATSEL="__WATSEL__"
i="$SLURM_ARRAY_TASK_ID"
rep="$OUT/rep_$i"
cd "$rep"
echo "prep center $i on $(hostname)"
"$MM" run -p "$GMXENV" bash "$MODULE/gmx/setup_system.sh" \
    input.pdb "$FF" "$WATER" "$WATERG" "$SALT" "$BOXD" "$FFSEL" "$WATSEL" "$FFDIR" "$MDPDIR"
echo "prep center $i done -> $rep/system.{gro,top}"
# move this task's logs to the run dir so the module dir stays clean
mkdir -p "$OUT/prep_logs"
mv "$MODULE/prep_${SLURM_ARRAY_JOB_ID}_${i}.out" \
   "$MODULE/prep_${SLURM_ARRAY_JOB_ID}_${i}.err" \
   "$OUT/prep_logs/" 2>/dev/null || true
