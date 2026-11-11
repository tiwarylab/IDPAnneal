#!/bin/bash
#SBATCH --job-name=tm_reference
#SBATCH --partition=beacon
#SBATCH --qos=medium
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=64gb
#SBATCH --time=0-06:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err
# build_reference (CPU). run_reference.sh exports IDPANNEAL_ROOT and passes the
# run.yaml (plus --run-id / --validation) as "$@", re-invoked inline here.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"   # per-job micromamba lockfile
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
export PYTHONUNBUFFERED=1
: "${IDPANNEAL_ROOT:?set IDPANNEAL_ROOT (run_reference.sh exports it on submit)}"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "Node: $(hostname)"
[ $# -ge 1 ] || { echo "pass the run.yaml path (plus any --run-id / --validation)"; exit 1; }
bash "$IDPANNEAL_ROOT/generation_and_backmapping/run_reference.sh" "$@"
echo "=== reference.sl done ==="
