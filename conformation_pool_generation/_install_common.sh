# _install_common.sh -- shared setup for the module-1 installers (sourced, not run).
# Resolves framework paths, the micromamba binary, tool locations, and the CUDA tags.
MODULE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh and edit."; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
[ -n "${TMPDIR:-}" ] && mkdir -p "$TMPDIR" 2>/dev/null || true
command -v "$MM" >/dev/null || { echo "ERROR: micromamba not at '$MM'"; exit 1; }

TOOLS="$MODULE/tools"
SIF="$TOOLS/colabfold/containers/colabfold.sif"
CFCACHE="$TOOLS/colabfold/cache"
CALV_ENV="$TOOLS/calvados/env"
CG2ALL_ENV="$TOOLS/cg2all/env"
HPSSS_ENV="$TOOLS/hpsss/env"
CALVADOS_REPO="$TOOLS/calvados/CALVADOS"

DRIVER_CUDA=""
command -v nvidia-smi >/dev/null && DRIVER_CUDA="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)"
TAG="${COLABFOLD_TAG:-}"
[ -z "$TAG" ] && { if [ -n "$DRIVER_CUDA" ] && [ "${DRIVER_CUDA%%.*}" -ge 13 ] 2>/dev/null; then TAG=1.6.2-cuda13; else TAG=1.6.2-cuda12; fi; }
OMM_CUDA="${OPENMM_CUDA_VERSION:-12.8}"
