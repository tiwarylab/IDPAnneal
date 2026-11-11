#!/bin/bash
# new_run.sh <fasta> [--name NAME] [--msa-depths "8,16 4,8"] [--cgmd calvados|hps-ss]
#            [--gen "bioemu idpforge"] [--run-id ID]
#   Create a system under $RUNS (<NAME>.fasta + <NAME>.yaml) and its first run.
#   NAME defaults to the FASTA header's first token.
#   --msa-depths  space-separated max_seq,max_extra_seq pairs; omit to skip ColabFold
#   --cgmd        calvados | hps-ss; omit to skip the CG half
#   --gen         direct generators (local-generators branch); omit if unused
#   --run-id      id for the first run (default: run_000)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"            # framework root
[ -f "$HERE/shared/paths.sh" ] || { echo "ERROR: $HERE/shared/paths.sh missing (copy shared/paths.sh.template)"; exit 1; }
source "$HERE/shared/paths.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"

FASTA_IN=""; NAME=""; MSA=""; CGMD=""; GEN=""; CLI_RUN_ID=""
while [ $# -gt 0 ]; do
  case "$1" in
    --name)       NAME="$2"; shift 2 ;;
    --msa-depths) MSA="$2"; shift 2 ;;
    --cgmd)       CGMD="$2"; shift 2 ;;
    --gen)        GEN="$2"; shift 2 ;;
    --run-id)     CLI_RUN_ID="$2"; shift 2 ;;
    *) if [ -z "$FASTA_IN" ]; then FASTA_IN="$1"; shift; else echo "unexpected arg: $1"; exit 1; fi ;;
  esac
done
[ -n "$FASTA_IN" ] || { echo "usage: new_run.sh <fasta> [--name NAME] [--msa-depths \"8,16 4,8\"] [--cgmd calvados|hps-ss] [--gen \"bioemu idpforge\"] [--run-id ID]"; exit 1; }
FASTA_IN="$(readlink -f "$FASTA_IN")"
[ -f "$FASTA_IN" ] || { echo "ERROR: fasta not found: $FASTA_IN"; exit 1; }

HDR_NAME="$(sed -n 's/^>[[:space:]]*//p' "$FASTA_IN" | head -1 | awk '{print $1}')"
[ -n "$HDR_NAME" ] || { echo "ERROR: no FASTA header (>...) in $FASTA_IN"; exit 1; }
[ -n "$NAME" ] || NAME="$HDR_NAME"

SYSTEM_ROOT="$RUNS/$NAME"
SYS_YAML="$SYSTEM_ROOT/$NAME.yaml"
[ -e "$SYS_YAML" ] && { echo "ERROR: system already exists: $SYS_YAML (use init_run.sh to add a run)"; exit 1; }
mkdir -p "$SYSTEM_ROOT"

# Write the sequence with a normalised header so the name the wrappers resolve
# (first header token) equals $NAME.
SEQ="$(awk '!/^>/{gsub(/[[:space:]]/,"");printf "%s",$0}' "$FASTA_IN")"
[ -n "$SEQ" ] || { echo "ERROR: no sequence in $FASTA_IN"; exit 1; }
printf '>%s\n%s\n' "$NAME" "$SEQ" > "$SYSTEM_ROOT/$NAME.fasta"

{
  echo "# System file for $NAME. Consumed by every wrapper as <run.yaml>."
  echo "fasta: $NAME.fasta"
  echo
  if [ -n "$MSA" ]; then
    echo "colabfold:"
    echo "  msa_depths:"
    for pair in $MSA; do
      ms="${pair%%,*}"; mes="${pair##*,}"
      echo "    - [$ms, $mes]"
    done
    echo
  fi
  [ -n "$CGMD" ] && echo "cgmd: $CGMD"
  [ -n "$GEN" ]  && echo "gen: [$(echo "$GEN" | tr ' ' ',' | sed 's/,/, /g')]"
} > "$SYS_YAML"

echo "created system $NAME -> $SYSTEM_ROOT"
echo "  fasta:  $SYSTEM_ROOT/$NAME.fasta"
echo "  system: $SYS_YAML"
exec bash "$HERE/init_run.sh" "$SYS_YAML" ${CLI_RUN_ID:+--run-id "$CLI_RUN_ID"}
