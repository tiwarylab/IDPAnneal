#!/bin/bash
# install.sh -- install all module-1 generators: ColabFold + the coarse-grained
# generators (CALVADOS, cg2all, HPS-SS). Runs the two installers in turn.
#
#   ./install.sh                 # everything (default)
#   ./install_cg.sh              # only the coarse-grained generators (no apptainer needed)
#   ./install_colabfold.sh       # only ColabFold (needs apptainer + internet)
#
# On clusters where ColabFold is not available or not wanted, run install_cg.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
"$HERE/install_colabfold.sh"
"$HERE/install_cg.sh"
echo "=== conformation_pool_generation install complete (ColabFold + CG generators) ==="
