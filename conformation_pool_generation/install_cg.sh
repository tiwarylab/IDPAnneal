#!/bin/bash
# install_cg.sh -- build the coarse-grained generators: CALVADOS, cg2all, HPS-SS.
# Conda/pip only; no container runtime needed. Separate from ColabFold
# (install_colabfold.sh).
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/_install_common.sh"
mkdir -p "$TOOLS"/calvados "$TOOLS"/cg2all
echo "openmm cuda: $OMM_CUDA"

# CALVADOS
if [ -d "$CALV_ENV" ]; then echo "[calvados] env -> skip";
else echo "[calvados] env"; "$MM" create -y -p "$CALV_ENV" --override-channels -c conda-forge \
    python=3.13 openmm=8.4 cuda-version=$OMM_CUDA mdanalysis=2.9 mdtraj=1.11 numpy pandas scipy pdbfixer;
  [ -d "$CALVADOS_REPO" ] || git clone https://github.com/KULL-Centre/CALVADOS.git "$CALVADOS_REPO";
  "$MM" run -p "$CALV_ENV" pip install "$CALVADOS_REPO"; fi

# cg2all
if [ -d "$CG2ALL_ENV" ]; then echo "[cg2all] env -> skip";
else echo "[cg2all] env"; "$MM" create -y -p "$CG2ALL_ENV" --override-channels -c conda-forge python=3.10 pip;
  "$MM" run -p "$CG2ALL_ENV" pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu;
  "$MM" run -p "$CG2ALL_ENV" pip install dgl==1.1.3 -f https://data.dgl.ai/wheels/torch-2.1/repo.html;
  "$MM" run -p "$CG2ALL_ENV" pip install torchdata==0.7.1 "numpy<2" e3nn==0.5.1;
  "$MM" run -p "$CG2ALL_ENV" pip install git+https://github.com/huhlim/cg2all.git; fi

# cg2all checkpoint
CKPT_DIR="$("$MM" run -p "$CG2ALL_ENV" python -c "import cg2all,os;print(os.path.join(os.path.dirname(cg2all.__file__),'model'))")"
mkdir -p "$CKPT_DIR"
if [ -s "$CKPT_DIR/CalphaBasedModel.ckpt" ]; then echo "[cg2all] checkpoint -> skip";
else echo "[cg2all] checkpoint"; curl -L -o "$CKPT_DIR/CalphaBasedModel.ckpt" "https://zenodo.org/record/8393343/files/CalphaBasedModel.ckpt?download=1"; fi

# HPS-SS (HOOMD v2 + gsd 2.x)
if [ -d "$HPSSS_ENV" ]; then echo "[hpsss] env -> skip";
else echo "[hpsss] env (HOOMD v2)"; "$MM" create -y -p "$HPSSS_ENV" --override-channels -c conda-forge \
  python=3.9 "hoomd=2.9.*" "gsd=2.*" numpy pyyaml; fi

echo "--- verify ---"
"$MM" run -p "$CALV_ENV" python -c "import calvados, pdbfixer; print('calvados OK')"
"$MM" run -p "$CG2ALL_ENV" python -c "import torch,dgl,e3nn,cg2all; print('cg2all OK')"
"$MM" run -p "$HPSSS_ENV" python -c "import hoomd, hoomd.deprecated, gsd.hoomd; print('hpsss (HOOMD v2) OK')"
echo "=== CG generators install complete ==="
