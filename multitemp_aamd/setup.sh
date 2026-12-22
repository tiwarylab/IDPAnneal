#!/bin/bash
# multitemp_aamd / setup.sh
#   ./setup.sh <run.yaml> [--run-id ID]
#
# Reads cluster centers from runs/<system>/<run_id>/clustering/selected_structures_all/
# and, for each center cc_<i>.pdb, sets up under
#   runs/<system>/<run_id>/multitemp_aamd/rep_<i>/
#     - GROMACS prep (system.gro + system.top)        [CPU, gmx-env]
#     - T_<temp>/ per temperature, each with OpenMM run files + production SLURM
#
# Prep is CPU + embarrassingly parallel across centers: this script writes a
# SLURM array (prep_array.sl) so all centers prep concurrently. It can also run
# prep sequentially here with --local.
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
source "$FRAMEWORK/shared/config.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"

GMX_ENV="$MODULE/tools/gmx-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"   # reuse run-spec/run-id

RUN_YAML=""; CLI_RUN_ID=""; LOCAL=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    --local)  LOCAL=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: setup.sh <run.yaml> [--run-id ID] [--local]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

# config getter (python via gmx-env, which has pyyaml? ensure; else use any env with yaml)
ycfg () { "$MM" run -p "$GMX_ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)" 2>/dev/null \
          || python3 -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)"; }

read FASTA CGMD NAME < <("$MM" run -p "$GMX_ENV" python "$HELPER" run-spec "$RUN_YAML" 2>/dev/null || python3 "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$GMX_ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID" 2>/dev/null || python3 "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
RUN_ROOT="$RUNS/$NAME/$RUN_ID"
CFG="$RUN_ROOT/config/sim.yaml"
[ -f "$CFG" ] || { echo "ERROR: missing $CFG (initialise this run with init_run.sh)"; exit 1; }
CENTERS_DIR="$RUN_ROOT/clustering"
OUT="$RUN_ROOT/multitemp_aamd"
[ -d "$CENTERS_DIR" ] || { echo "ERROR: no cluster centers at $CENTERS_DIR (run clustering first)"; exit 1; }
mkdir -p "$OUT"
record_config "$CFG" "$OUT/sim.used.yaml"
record_config "$RUN_YAML" "$RUN_ROOT/run.used.yaml"

# read config
FF="$(ycfg forcefield)"; WATER="$(ycfg water)"; WATERG="$(ycfg water_gmx)"
SALT="$(ycfg salt_conc)"; BOXD="$(ycfg box_dist)"
FFSEL="$(ycfg ff_select)"; WATSEL="$(ycfg water_select)"
EQUIL="$(ycfg equil_ns)"; PROD="$(ycfg train_ns)"; TEMPS="$(ycfg temperatures)"
WALL="$(ycfg walltime)"; [ -n "$WALL" ] || WALL="23:59:59"
EXTEND="$(ycfg total_ns)" || { echo "ERROR: total_ns is required" >&2; exit 1; }
[ -n "$EXTEND" ] || { echo "ERROR: total_ns is empty" >&2; exit 1; }
EXTWALL="$(ycfg extend_walltime)"; [ -n "$EXTWALL" ] || EXTWALL="$WALL"
EXTMARK="extension_${EXTEND}.finished"

ENGINE="$(ycfg engine)"; [ -n "$ENGINE" ] && [ "$ENGINE" != "None" ] || ENGINE="stock"
case "$ENGINE" in
  cupotential) OMMENV="$MODULE/tools/cupotential-env"
               PROD_SCRIPT="run_production_cupotential.py"
               EQUIL_SCRIPT="run_equilibrate_cupotential.py" ;;
  stock)       OMMENV="$MODULE/tools/omm-env"
               PROD_SCRIPT="run_production.py"
               EQUIL_SCRIPT="run_equilibrate.py" ;;
  *) echo "ERROR: unknown engine '$ENGINE' (cupotential|stock)"; exit 1 ;;
esac
echo "    engine=$ENGINE"

# storage toggles -> 1/0 for the env vars run_production.py reads
_wdcd="$(ycfg save_water_dcd)"; _xml="$(ycfg save_xml_state)"; WDCD_NS="$(ycfg water_dcd_ns)"
case "${_wdcd,,}" in true|1|yes) SAVE_WATER_DCD=1;; *) SAVE_WATER_DCD=0;; esac
case "${_xml,,}"  in true|1|yes) SAVE_XML_STATE=1;; *) SAVE_XML_STATE=0;; esac
[ -n "$WDCD_NS" ] && [ "$WDCD_NS" != "None" ] || WDCD_NS=10
echo "=== multitemp_aamd: $NAME / $RUN_ID ==="
echo "    ff=$FF water=$WATER salt=$SALT box_d=$BOXD  equil=${EQUIL}ns prod=${PROD}ns temps=[$TEMPS]"

# enumerate centers
mapfile -t CENTERS < <(ls "$CENTERS_DIR"/cc_*.pdb 2>/dev/null | sort -V)
[ "${#CENTERS[@]}" -gt 0 ] || { echo "ERROR: no cc_*.pdb in $CENTERS_DIR"; exit 1; }
echo "    ${#CENTERS[@]} cluster centers found"

# stage per-center rep dirs (prep inputs) and per-temp OpenMM dirs
for cc in "${CENTERS[@]}"; do
  i="$(basename "$cc" | sed 's/cc_//; s/.pdb//')"
  rep="$OUT/rep_$i"; mkdir -p "$rep"
  cp "$cc" "$rep/input.pdb"
  # per-temperature OpenMM run dirs
  for T in $TEMPS; do
    td="$rep/T_$T"; mkdir -p "$td"
    ln -sf "$MODULE/forcefields/${FF}.ff" "$td/${FF}.ff"
    # production SLURM with temp + prod length filled in
    sed -e "s/__TEMP__/$T/g" -e "s/__PROD__/$PROD/g" -e "s/__EQUIL__/$EQUIL/g" -e "s|__WALLTIME__|$WALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__PROD_SCRIPT__|$PROD_SCRIPT|g" -e "s|__EQUIL_SCRIPT__|$EQUIL_SCRIPT|g" -e "s|__ENGINE__|$ENGINE|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/production.sl" > "$td/production.sl"
    sed -e "s/__TEMP__/$T/g" -e "s/__PROD__/$PROD/g" -e "s|__WALLTIME__|$WALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__PROD_SCRIPT__|$PROD_SCRIPT|g" -e "s|__EQUIL_SCRIPT__|$EQUIL_SCRIPT|g" -e "s|__ENGINE__|$ENGINE|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/restart.sl" > "$td/restart.sl"
    sed -e "s/__TEMP__/$T/g" -e "s/__EXTEND__/$EXTEND/g" -e "s/__EXTMARK__/$EXTMARK/g" -e "s/__EQUIL__/$EQUIL/g" -e "s|__EXTWALLTIME__|$EXTWALL|g" -e "s|__OMMENV__|$OMMENV|g" -e "s|__PROD_SCRIPT__|$PROD_SCRIPT|g" -e "s|__EQUIL_SCRIPT__|$EQUIL_SCRIPT|g" -e "s|__ENGINE__|$ENGINE|g" -e "s|__OMMDIR__|$MODULE/openmm|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" -e "s/__SAVE_WATER_DCD__/$SAVE_WATER_DCD/g" -e "s/__WATER_DCD_NS__/$WDCD_NS/g" -e "s/__SAVE_XML_STATE__/$SAVE_XML_STATE/g" \
        "$MODULE/slurm/extend.sl" > "$td/extend.sl"
  done
done

# write the prep SLURM array (one array task per center; CPU)
NMAX=$(( ${#CENTERS[@]} - 1 ))
sed -e "s|__OUT__|$OUT|g" -e "s|__MODULE__|$MODULE|g" -e "s|__FFDIR__|$MODULE/forcefields|g" \
    -e "s|__MDPDIR__|$MODULE/gmx/mdp|g" -e "s|__GMXENV__|$GMX_ENV|g" -e "s|__MM__|$MM|g" -e "s|__SHAREDDIR__|$FRAMEWORK/shared|g" \
    -e "s|__FF__|$FF|g" -e "s|__WATER__|$WATER|g" -e "s|__WATERG__|$WATERG|g" \
    -e "s|__SALT__|$SALT|g" -e "s|__BOXD__|$BOXD|g" -e "s|__FFSEL__|$FFSEL|g" -e "s|__WATSEL__|$WATSEL|g" \
    -e "s|__NMAX__|$NMAX|g" \
    "$MODULE/slurm/prep_array.sl" > "$OUT/prep_array.sl"

echo
# --local: run GROMACS prep here instead of via prep_array.sl
if [ "$LOCAL" = "1" ]; then
  shopt -s nullglob; reps=( "$OUT"/rep_*/ ); shopt -u nullglob
  [ ${#reps[@]} -gt 0 ] || { echo "ERROR: --local: no rep_*/ dirs in $OUT"; exit 1; }
  for rep in "${reps[@]}"; do
    echo "  [local] prep $rep"
    ( cd "$rep" && "$MM" run -p "$GMX_ENV" bash "$MODULE/gmx/setup_system.sh" input.pdb "$FF" "$WATER" "$WATERG" "$SALT" "$BOXD" "$FFSEL" "$WATSEL" "$MODULE/forcefields" "$MODULE/gmx/mdp" ) || { echo "ERROR: --local prep failed in $rep"; exit 1; }
  done
  echo "  [local] prep done for ${#reps[@]} center(s)"
fi

echo "Setup complete -> $OUT"
echo "Next:"
echo "  1) GROMACS prep (skip if you used --local; otherwise):"
echo "       sbatch $OUT/prep_array.sl"
echo "     (one center locally:  cd $OUT/rep_<i> && \\"
echo "        $MM run -p $GMX_ENV bash $MODULE/gmx/setup_system.sh input.pdb $FF $WATER $WATERG $SALT $BOXD $FFSEL $WATSEL $MODULE/forcefields $MODULE/gmx/mdp)"
echo "  2) Production (GPU) per center/temperature. Each T_<temp>/ already has its"
echo "     production.sl, which symlinks system.{gro,top} + the force field from the"
echo "     parent rep, runs ${EQUIL} ns equilibration then ${PROD} ns production:"
echo "       cd $OUT/rep_<i>/T_<temp> && sbatch production.sl"
echo "     restart.sl resumes an interrupted run from state_latest.chk."
