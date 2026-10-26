#!/bin/bash
# install.sh -- build both learning_thermodynamics envs under ./tools/:
#   amino-env : CPU (vendored AMINO: numpy, mdtraj, tqdm, sklearn)
#   spib-env  : GPU (torch + CUDA) for SPIB training
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
AENV="$MODULE/tools/amino-env"; SENV="$MODULE/tools/spib-tm-env"
mkdir -p "$MODULE/tools"

# 1) AMINO env (CPU)
if [ -d "$AENV" ]; then echo "[1/2] amino-env exists -> skip";
else echo "[1/2] amino-env (CPU)"; "$MM" create -y -p "$AENV" -c conda-forge \
  python=3.11 numpy scipy mdtraj tqdm pyyaml matplotlib scikit-learn; fi
"$MM" run -p "$AENV" python -c "import sys; sys.path.insert(0,'$MODULE/amino'); from amino import AMINO; print('amino-env + vendored AMINO OK')"

# 2) SPIB env (GPU, torch)
if [ -d "$SENV" ]; then echo "[2/2] spib-tm-env exists -> skip";
else echo "[2/2] spib-tm-env (GPU torch + einops, for SPIB + TM)"; "$MM" create -y -p "$SENV" \
  -c pytorch -c nvidia -c conda-forge \
  python=3.11 pytorch pytorch-cuda=12.1 numpy scikit-learn matplotlib einops pyyaml tqdm scipy; fi
"$MM" run -p "$SENV" python -c "import torch; print('spib-tm-env torch', torch.__version__, 'cuda-avail', torch.cuda.is_available())"
echo "=== learning_thermodynamics install complete: amino-env + spib-env ==="
