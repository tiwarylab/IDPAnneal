#!/bin/bash
#SBATCH --job-name=writhe
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --mem=48gb
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# Writhe feature stage (GPU: writhe on the CA trace). Placeholders filled by run_writhe.sh.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; WENV=__WRITHE_ENV__
MT_DIR=__MT_DIR__; OUT_DIR=__OUT_DIR__; CFG=__CFG__
WRITHE_PY=__WRITHE_PY__
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
echo "Node: $(hostname)"; nvidia-smi
"$MM" run -p "$WENV" python "$WRITHE_PY" \
    --mt-dir "$MT_DIR" --out-dir "$OUT_DIR" --config "$CFG" --cuda
echo "=== writhe done ==="
