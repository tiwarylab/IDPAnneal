#!/bin/bash
# install.sh -- build the two envs for multitemp_aamd under ./tools/:
#   gmx-env : GROMACS (CPU) for system prep
#   omm-env : OpenMM + ParmEd + MDTraj + NetCDF4 (CUDA) for equil + production
# Run on Linux + NVIDIA GPU (omm-env needs CUDA; gmx-env is CPU).
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
GMX_ENV="$MODULE/tools/gmx-env"
OMM_ENV="$MODULE/tools/omm-env"
mkdir -p "$MODULE/tools"

OMM_CUDA="${OPENMM_CUDA_VERSION:-12.8}"

# 1) GROMACS env (CPU)
if [ -d "$GMX_ENV" ]; then echo "[1/2] gmx-env exists -> skip";
else echo "[1/2] gmx-env (GROMACS CPU)";
  "$MM" create -y -p "$GMX_ENV" --override-channels -c conda-forge gromacs python=3.11 pyyaml; fi

# 2) OpenMM env (CUDA)
if [ -d "$OMM_ENV" ]; then echo "[2/2] omm-env exists -> skip";
else echo "[2/2] omm-env (OpenMM CUDA + ParmEd + MDTraj + NetCDF4)";
  "$MM" create -y -p "$OMM_ENV" --override-channels -c conda-forge \
    python=3.11 openmm cuda-version="$OMM_CUDA" parmed mdtraj netcdf4 numpy pyyaml; fi

echo "--- verify ---"
"$MM" run -p "$GMX_ENV" gmx --version 2>/dev/null | head -1 || echo "  (gmx check: run on a node)"
"$MM" run -p "$OMM_ENV" python -c "import openmm, parmed, mdtraj, netCDF4; print('omm-env OK')"
echo "=== multitemp_aamd install complete: tools/gmx-env + tools/omm-env ==="
echo "NOTE: the production SLURM activates 'idp-env'. Either rename omm-env to that,"
echo "      or edit slurm/production.sl to 'micromamba activate $OMM_ENV'."
