#!/bin/bash
# install.sh -- build the HPS-SS env (HOOMD-blue v2) under ./tools/hoomd-env.
# HOOMD v2 is required: the generator uses the v2 API (hoomd.deprecated,
# hoomd.context.initialize, hoomd.md.pair.table), which was removed in v3+.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODULE="$(cd "$HERE/.." && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: copy $FRAMEWORK/shared/paths.sh.template to paths.sh"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${MAMBA_BIN:?set MAMBA_BIN in shared/paths.sh}"
MM="$MAMBA_BIN"
ENV="$HERE/tools/hoomd-env"
mkdir -p "$HERE/tools"

if [ -d "$ENV" ]; then
  echo "hoomd-env exists -> skip (delete tools/hoomd-env to rebuild)"
else
  echo "building hoomd-env (HOOMD-blue v2 + gsd + numpy + pyyaml)"
  # pin HOOMD v2.9.* for the v2 API (the deprecated module the generator uses)
  "$MM" create -y -p "$ENV" -c conda-forge \
    python=3.9 "hoomd=2.9.*" "gsd=2.*" numpy pyyaml
fi

# verify the v2 API the generator needs is present
"$MM" run -p "$ENV" python -c "
import hoomd, hoomd.md, hoomd.deprecated
import gsd.hoomd, gsd.pygsd, numpy, yaml
print('hoomd', hoomd.__version__)
assert hoomd.__version__.startswith('2.'), 'need HOOMD v2 (got %s)' % hoomd.__version__
print('hoomd-env OK: HOOMD v2 API (deprecated, context, md.pair.table) available')
"
echo "=== HPS-SS install complete: hoomd-env (HOOMD v2) ==="
