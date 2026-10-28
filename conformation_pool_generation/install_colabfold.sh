#!/bin/bash
# install_colabfold.sh -- build the ColabFold container + download AF2 weights.
# Needs apptainer (or singularity) on PATH and internet access. Separate from the
# coarse-grained generators (install_cg.sh), which need neither.
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/_install_common.sh"
command -v apptainer >/dev/null || { echo "ERROR: apptainer not on PATH (module load apptainer?)"; exit 1; }
mkdir -p "$TOOLS"/colabfold/containers "$TOOLS"/colabfold/cache
echo "driver CUDA: ${DRIVER_CUDA:-unknown}   colabfold tag: $TAG"

ulimit -u "$(ulimit -Hu)" 2>/dev/null || true   # raise soft process limit for the SIF build
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$TOOLS/colabfold/tmp}"
mkdir -p "$APPTAINER_TMPDIR"

if [ -f "$SIF" ]; then echo "[colabfold] .sif exists -> skip";
else echo "[colabfold] pulling image (if ghcr is throttled, copy a .sif to $SIF and re-run)";
  apptainer pull "$SIF" "docker://ghcr.io/sokrypton/colabfold:$TAG"; fi

if ls "$CFCACHE"/colabfold/params/*.npz >/dev/null 2>&1; then echo "[colabfold] weights -> skip";
else echo "[colabfold] AF2 weights"; apptainer run --nv -B "$CFCACHE":/cache "$SIF" python -m colabfold.download; fi
echo "=== colabfold install complete ==="
