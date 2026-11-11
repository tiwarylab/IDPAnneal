#!/bin/bash
# init_run.sh <system.yaml> [--run-id ID]
#   Create a new run directory under an existing system and populate its config/
#   from every module default. Prints the run path on the last line.
#   --run-id ID   use this id (ID='auto' makes a timestamp); default: next run_NNN
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"            # framework root
[ -f "$HERE/shared/paths.sh" ] || { echo "ERROR: $HERE/shared/paths.sh missing (copy shared/paths.sh.template)"; exit 1; }
source "$HERE/shared/paths.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"

SYS_YAML=""; CLI_RUN_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id) CLI_RUN_ID="$2"; shift 2 ;;
    *) if [ -z "$SYS_YAML" ]; then SYS_YAML="$1"; shift; else echo "unexpected arg: $1"; exit 1; fi ;;
  esac
done
[ -n "$SYS_YAML" ] || { echo "usage: init_run.sh <system.yaml> [--run-id ID]"; exit 1; }
SYS_YAML="$(readlink -f "$SYS_YAML")"
[ -f "$SYS_YAML" ] || { echo "ERROR: system file not found: $SYS_YAML"; exit 1; }
SYS_DIR="$(dirname "$SYS_YAML")"

# NAME is the first FASTA header token, as helper.read_fasta / run-spec resolve it.
FASTA="$(sed -n 's/^[[:space:]]*fasta[[:space:]]*:[[:space:]]*//p' "$SYS_YAML" \
          | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//; s/^["'\'']//; s/["'\'']$//' | head -1)"
[ -n "$FASTA" ] || { echo "ERROR: no 'fasta:' key in $SYS_YAML"; exit 1; }
case "$FASTA" in /*) ;; *) FASTA="$SYS_DIR/$FASTA" ;; esac
[ -f "$FASTA" ] || { echo "ERROR: fasta not found: $FASTA (relative to $SYS_DIR)"; exit 1; }
NAME="$(sed -n 's/^>[[:space:]]*//p' "$FASTA" | head -1 | awk '{print $1}')"
[ -n "$NAME" ] || { echo "ERROR: no FASTA header in $FASTA"; exit 1; }

SYSTEM_ROOT="$RUNS/$NAME"
mkdir -p "$SYSTEM_ROOT"
if [ "$(readlink -f "$SYS_DIR")" != "$(readlink -f "$SYSTEM_ROOT")" ]; then
  echo "note: system file is not under \$RUNS/$NAME; the run goes under $SYSTEM_ROOT, which is where the wrappers resolve this sequence"
fi

if [ -n "$CLI_RUN_ID" ]; then
  if [ "$CLI_RUN_ID" = "auto" ]; then RUN_ID="$(date +%Y%m%d_%H%M%S)"; else RUN_ID="$CLI_RUN_ID"; fi
else
  n=0
  while [ -d "$SYSTEM_ROOT/$(printf 'run_%03d' "$n")" ]; do n=$((n+1)); done
  RUN_ID="$(printf 'run_%03d' "$n")"
fi
RUN_ROOT="$SYSTEM_ROOT/$RUN_ID"
[ -e "$RUN_ROOT" ] && { echo "ERROR: run already exists: $RUN_ROOT (use a different --run-id)"; exit 1; }
mkdir -p "$RUN_ROOT/config"

# Copy each module's default into the run's config/, dropping the .default marker.
# <module>/config/<x>.default.yaml -> config/<x>.yaml. One level per module, so
# engine configs nested deeper (e.g. hps_ss/config) are left alone.
shopt -s nullglob
copied=0
for def in "$HERE"/*/config/*.default.yaml; do
  cp "$def" "$RUN_ROOT/config/$(basename "${def%.default.yaml}").yaml"
  copied=$((copied+1))
done
shopt -u nullglob
[ "$copied" -gt 0 ] || { echo "ERROR: no <module>/config/*.default.yaml under $HERE"; rmdir "$RUN_ROOT/config" "$RUN_ROOT" 2>/dev/null; exit 1; }

MSA="$(sed -n '/^[[:space:]]*colabfold[[:space:]]*:/,/^[^[:space:]]/p' "$SYS_YAML" | grep -c '^[[:space:]]*-[[:space:]]*\[' || true)"
CGMD="$(sed -n 's/^[[:space:]]*cgmd[[:space:]]*:[[:space:]]*//p' "$SYS_YAML" | sed 's/[[:space:]]*#.*$//; s/[[:space:]]*$//' | head -1)"

cat > "$RUN_ROOT/README.md" <<EOF
# $NAME / $RUN_ID

System: $SYS_YAML
Config for this run: config/ ($copied files copied from the module defaults).
Edit config/ to tune this run; each stage copies the file it reads to
<stage>/<name>.used.yaml beside its output.

Module 1 choices live in the system file ($(basename "$SYS_YAML")):
  colabfold.msa_depths : $([ "${MSA:-0}" -gt 0 ] && echo "$MSA depth(s) set" || echo "none (ColabFold skipped)")
  cgmd                 : ${CGMD:-none (CG half skipped)}

Run stages with:  <wrapper> $SYS_YAML --run-id $RUN_ID
EOF

echo "initialised $NAME / $RUN_ID"
echo "$RUN_ROOT"
