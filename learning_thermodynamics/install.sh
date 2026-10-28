#!/bin/bash
# install.sh -- build the single combined IDPAnneal env under ./tools/idp-env:
#   mdtraj + scipy + sklearn + matplotlib (AMINO, SPIB prep/analysis, build_reference, backmap)
#   + pytorch(+CUDA) + einops           (SPIB training, TM training, TM sampling)
# One env for the whole learning_thermodynamics + generation_and_backmapping pipeline.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
[ -n "${TMPDIR:-}" ] && mkdir -p "$TMPDIR" 2>/dev/null || true
ENV="$MODULE/tools/idp-env"
mkdir -p "$MODULE/tools"

if [ -d "$ENV" ]; then
  echo "idp-env exists -> skip (delete tools/idp-env to rebuild)"
else
  # --override-channels: use ONLY the channels named here (never the fresh-micromamba
  # default, repo.anaconda.com, which can stall the solve).
  if [ "${SPLIT_BUILD:-0}" = "1" ]; then
    # Two-transaction build for memory-capped login nodes: the light packages
    # first, then pytorch/cuda separately, so the peak linking memory stays lower
    # and the login node does not kill the build.
    echo "building idp-env (SPLIT_BUILD: light packages, then pytorch separately)"
    "$MM" create -y -p "$ENV" --override-channels -c conda-forge \
      python=3.11 numpy scipy mdtraj scikit-learn matplotlib pyyaml tqdm einops
    # Force the CUDA build from the pytorch channel. Without the channel-qualified
    # spec + build-string match, the solver can pick conda-forge's cpu_generic
    # pytorch (which leaves torch.cuda unavailable). pytorch::pytorch pins the
    # channel; the pytorch-cuda metapackage selects the matching CUDA build.
    "$MM" install -y -p "$ENV" --override-channels -c pytorch -c nvidia -c conda-forge \
      "pytorch::pytorch" "pytorch::pytorch-cuda=12.1"
  else
    echo "building idp-env (mdtraj + pytorch-cuda + einops; combined solve)"
    "$MM" create -y -p "$ENV" --override-channels \
      -c pytorch -c nvidia -c conda-forge \
      python=3.11 \
      pytorch pytorch-cuda=12.1 einops \
      numpy scipy mdtraj scikit-learn matplotlib pyyaml tqdm \
    || { echo "ERROR: env build failed. On a memory-capped login node, retry with"; \
         echo "  SPLIT_BUILD=1 ./install.sh   (builds in two smaller transactions)."; exit 1; }
  fi
fi

# verify every stage's imports in the one env
"$MM" run -p "$ENV" python -c "
import sys
import numpy, scipy, sklearn, matplotlib, yaml, tqdm
import mdtraj; print('mdtraj', mdtraj.__version__)
import torch; print('torch', torch.__version__, 'cuda-avail', torch.cuda.is_available())
import einops; print('einops', einops.__version__)
sys.path.insert(0, '$MODULE/amino'); from amino import AMINO
sys.path.insert(0, '$MODULE/tm/thermodynamic-maps/src'); import tm.core.loader, tm.architectures.unet_1d
print('idp-env OK: AMINO + SPIB + TM (thermodynamic-maps) + mdtraj all import')
"
echo "=== install complete: single idp-env (learning_thermodynamics + generation_and_backmapping) ==="
