#!/bin/bash
#SBATCH --job-name=amino
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 16
#SBATCH --mem=32gb
#SBATCH --time=12:00:00
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# AMINO stage (CPU: trajectory I/O, CV pass, distortion matrix, KDE).
# Placeholders filled by run_amino.sh; submitted from the AMINO output dir.
# own micromamba lockfile per job: the default lives on shared storage
# and dozens of simultaneous jobs contend for it
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; AENV=__AMINO_ENV__
MT_DIR=__MT_DIR__; OUT_DIR=__OUT_DIR__; CFG=__CFG__
AMINO_PY=__AMINO_PY__
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"
"$MM" run -p "$AENV" python "$AMINO_PY" \
    --mt-dir "$MT_DIR" --out-dir "$OUT_DIR" --config "$CFG"
echo "=== AMINO done ==="
