#!/bin/bash
# install.sh -- one-time installer for conformation_pool_generation.
# Builds colabfold/calvados/cg2all/hpsss under ./tools/. Run on Linux + NVIDIA GPU.
#   (framework paths come from ../shared/paths.sh)
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh and edit."; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
command -v "$MM" >/dev/null || { echo "ERROR: micromamba not at '$MM'"; exit 1; }
command -v apptainer >/dev/null || { echo "ERROR: apptainer not on PATH"; exit 1; }

TOOLS="$MODULE/tools"
SIF="$TOOLS/colabfold/containers/colabfold.sif"
CFCACHE="$TOOLS/colabfold/cache"
CALV_ENV="$TOOLS/calvados/env"
CG2ALL_ENV="$TOOLS/cg2all/env"
HPSSS_ENV="$TOOLS/hpsss/env"
CALVADOS_REPO="$TOOLS/calvados/CALVADOS"
mkdir -p "$TOOLS"/colabfold/containers "$TOOLS"/colabfold/cache "$TOOLS"/calvados "$TOOLS"/cg2all

DRIVER_CUDA=""
command -v nvidia-smi >/dev/null && DRIVER_CUDA="$(nvidia-smi 2>/dev/null | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | grep -oE '[0-9]+\.[0-9]+' | head -1 || true)"
echo "driver CUDA: ${DRIVER_CUDA:-unknown}"
TAG="${COLABFOLD_TAG:-}"
[ -z "$TAG" ] && { if [ -n "$DRIVER_CUDA" ] && [ "${DRIVER_CUDA%%.*}" -ge 13 ] 2>/dev/null; then TAG=1.6.2-cuda13; else TAG=1.6.2-cuda12; fi; }
OMM_CUDA="${OPENMM_CUDA_VERSION:-12.8}"
echo "colabfold tag: $TAG   openmm cuda: $OMM_CUDA"

# 1. ColabFold image (ghcr may be throttled; pre-seed the .sif to skip the pull)
if [ -f "$SIF" ]; then echo "[1/6] .sif exists -> skip";
else echo "[1/6] pulling ColabFold image (if ghcr is throttled, copy a .sif to $SIF and re-run)";
  apptainer pull "$SIF" "docker://ghcr.io/sokrypton/colabfold:$TAG"; fi

# 2. AF2 weights
if ls "$CFCACHE"/colabfold/params/*.npz >/dev/null 2>&1; then echo "[2/6] weights -> skip";
else echo "[2/6] AF2 weights"; apptainer run --nv -B "$CFCACHE":/cache "$SIF" python -m colabfold.download; fi

# 3. CALVADOS env
if [ -d "$CALV_ENV" ]; then echo "[3/6] calvados env -> skip";
else echo "[3/6] calvados env"; "$MM" create -y -p "$CALV_ENV" --override-channels -c conda-forge \
    python=3.13 openmm=8.4 cuda-version=$OMM_CUDA mdanalysis=2.9 mdtraj=1.11 numpy pandas scipy pdbfixer;
  [ -d "$CALVADOS_REPO" ] || git clone https://github.com/KULL-Centre/CALVADOS.git "$CALVADOS_REPO";
  "$MM" run -p "$CALV_ENV" pip install "$CALVADOS_REPO"; fi

# 4. cg2all env (pinned)
if [ -d "$CG2ALL_ENV" ]; then echo "[4/6] cg2all env -> skip";
else echo "[4/6] cg2all env"; "$MM" create -y -p "$CG2ALL_ENV" --override-channels -c conda-forge python=3.10 pip;
  "$MM" run -p "$CG2ALL_ENV" pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu;
  "$MM" run -p "$CG2ALL_ENV" pip install dgl==1.1.3 -f https://data.dgl.ai/wheels/torch-2.1/repo.html;
  "$MM" run -p "$CG2ALL_ENV" pip install torchdata==0.7.1 "numpy<2" e3nn==0.5.1;
  "$MM" run -p "$CG2ALL_ENV" pip install git+https://github.com/huhlim/cg2all.git; fi

# 5. cg2all checkpoint (direct curl)
CKPT_DIR="$("$MM" run -p "$CG2ALL_ENV" python -c "import cg2all,os;print(os.path.join(os.path.dirname(cg2all.__file__),'model'))")"
mkdir -p "$CKPT_DIR"
if [ -s "$CKPT_DIR/CalphaBasedModel.ckpt" ]; then echo "[5/6] checkpoint -> skip";
else echo "[5/6] cg2all checkpoint"; curl -L -o "$CKPT_DIR/CalphaBasedModel.ckpt" "https://zenodo.org/record/8393343/files/CalphaBasedModel.ckpt?download=1"; fi

# 6. HPS-SS env (HOOMD-blue v2 + gsd 2.x; the generator uses the v2 API)
if [ -d "$HPSSS_ENV" ]; then echo "[6/6] hpsss env -> skip";
else echo "[6/6] hpsss env (HOOMD v2)"; "$MM" create -y -p "$HPSSS_ENV" --override-channels -c conda-forge \
  python=3.9 "hoomd=2.9.*" "gsd=2.*" numpy pyyaml; fi

echo "--- verify ---"
"$MM" run -p "$CALV_ENV" python -c "import calvados, pdbfixer; print('calvados OK')"
"$MM" run -p "$CG2ALL_ENV" python -c "import torch,dgl,e3nn,cg2all; print('cg2all OK')"
"$MM" run -p "$HPSSS_ENV" python -c "import hoomd, hoomd.deprecated, gsd.hoomd; print('hpsss (HOOMD v2) OK')"
echo "=== install complete: tools under $TOOLS ==="
