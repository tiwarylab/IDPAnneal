#!/bin/bash
# install.sh -- build the clustering env under ./tools/. CPU only, no GPU needed.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
[ -n "${TMPDIR:-}" ] && mkdir -p "$TMPDIR" 2>/dev/null || true
ENV="$MODULE/tools/env"
mkdir -p "$MODULE/tools"
if [ -d "$ENV" ]; then echo "clustering env exists -> skip";
else echo "creating clustering env";
  "$MM" create -y -p "$ENV" --override-channels -c conda-forge \
    python=3.11 mdtraj scikit-learn scipy numpy pandas matplotlib natsort pyyaml;
fi
"$MM" run -p "$ENV" python -c "import mdtraj, sklearn, scipy, yaml; print('clustering env OK')"
echo "=== clustering install complete: env under $ENV ==="
