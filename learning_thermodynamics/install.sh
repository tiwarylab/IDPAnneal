#!/bin/bash
# install.sh -- build the AMINO-stage env under ./tools/ (CPU; vendored AMINO,
# no af2rave package install).
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"; ENV="$MODULE/tools/amino-env"
mkdir -p "$MODULE/tools"
if [ -d "$ENV" ]; then echo "amino-env exists -> skip";
else echo "creating amino-env"; "$MM" create -y -p "$ENV" -c conda-forge \
  python=3.11 numpy scipy mdtraj tqdm pyyaml matplotlib scikit-learn; fi
"$MM" run -p "$ENV" python -c "import numpy,mdtraj,tqdm,yaml; print('amino-env OK')"
"$MM" run -p "$ENV" python -c "import sys; sys.path.insert(0,'$MODULE/amino'); from af2amino import AMINO; print('vendored AMINO OK')"
echo "=== AMINO stage install complete: $ENV ==="
