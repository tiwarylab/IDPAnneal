#!/bin/bash
# =============================================================================
# launch_campaign.sh  --  idempotent launcher for the multi-temperature MD
# campaign (all centers x all temperatures). Re-run it repeatedly; each run
# submits ONLY the (center,temperature) runs that are neither finished nor
# already in the queue. Converges to all-finished.
#
#   ./launch_campaign.sh <run.yaml> [--run-id ID] [--max-resubmit N] [--dry-run]
#
# For each rep_<i>/T_<temp>:
#   - simulation.finished present   -> SKIP (done)
#   - a job for it is in squeue      -> SKIP (running/queued)
#   - resubmit count >= max          -> SKIP + WARN (likely broken; investigate)
#   - otherwise                      -> sbatch production.sl (resumes from
#                                       state_latest.chk via the step-accounting
#                                       fix, so it converges to the target length)
#
# Scavenger note: SLURM auto-requeues preempted jobs (production.sl has
# --requeue), so this launcher is the safety net for runs that FULLY die
# (crash, requeue disabled, wall without requeue), not for routine preemption.
# =============================================================================
set -euo pipefail
MODULE="$(cd "$(dirname "$0")" && pwd)"
FRAMEWORK="$(cd "$MODULE/.." && pwd)"
[ -f "$FRAMEWORK/shared/paths.sh" ] || { echo "ERROR: $FRAMEWORK/shared/paths.sh missing"; exit 1; }
source "$FRAMEWORK/shared/paths.sh"
: "${RUNS:?set RUNS in shared/paths.sh}"; : "${MAMBA_BIN:?set MAMBA_BIN}"
export PATH="$(dirname "$MAMBA_BIN"):$PATH"
MM="$MAMBA_BIN"
GMX_ENV="$MODULE/tools/gmx-env"
HELPER="$FRAMEWORK/conformation_pool_generation/helper.py"
CFG="$MODULE/config/sim.yaml"

RUN_YAML=""; CLI_RUN_ID=""; MAXRESUB=20; DRYRUN=0; EXTEND=0
while [ $# -gt 0 ]; do
  case "$1" in
    --run-id)       CLI_RUN_ID="$2"; shift 2 ;;
    --max-resubmit) MAXRESUB="$2"; shift 2 ;;
    --extend) EXTEND=1; shift ;;
    --dry-run)      DRYRUN=1; shift ;;
    *) if [ -z "$RUN_YAML" ]; then RUN_YAML="$1"; shift; else echo "unexpected: $1"; exit 1; fi ;;
  esac
done
[ -n "$RUN_YAML" ] || { echo "usage: launch_campaign.sh <run.yaml> [--run-id ID] [--max-resubmit N] [--dry-run]"; exit 1; }
RUN_YAML="$(readlink -f "$RUN_YAML")"
[ -f "$RUN_YAML" ] || { echo "ERROR: run file not found: $RUN_YAML"; exit 1; }

# config getter (list -> space-joined)
ycfg () { "$MM" run -p "$GMX_ENV" python -c "import yaml;v=yaml.safe_load(open('$CFG'))['$1'];print(' '.join(map(str,v)) if isinstance(v,list) else v)"; }

read FASTA CGMD NAME < <("$MM" run -p "$GMX_ENV" python "$HELPER" run-spec "$RUN_YAML")
RUN_ID="$("$MM" run -p "$GMX_ENV" python "$HELPER" resolve-run-id "$RUN_YAML" "$CLI_RUN_ID")"
BASE="$RUNS/$NAME/$RUN_ID/multitemp_aamd"
[ -d "$BASE" ] || { echo "ERROR: $BASE not found (run setup.sh first)"; exit 1; }
TEMPS="$(ycfg temperatures)"

# enumerate centers from the rep_* dirs that exist
mapfile -t REPS < <(ls -d "$BASE"/rep_* 2>/dev/null | sort -V)
[ "${#REPS[@]}" -gt 0 ] || { echo "ERROR: no rep_* dirs in $BASE (run setup.sh)"; exit 1; }

# snapshot my current job names once (cheap; avoids a squeue call per dir)
RUNNING="$(squeue -u "$USER" -h -o '%j' 2>/dev/null || true)"

MARKER="simulation.finished"; SCRIPT="production.sl"; PREFIX="aamd"; CNTF=".resubmit_count"
if [ "$EXTEND" = "1" ]; then
  TOTAL="$(ycfg total_ns)"; [ -n "$TOTAL" ] || TOTAL="unknown"
  MARKER="extension_${TOTAL}.finished"; SCRIPT="extend.sl"; PREFIX="ext"
  CNTF=".extend_count_${TOTAL}"
fi
echo "=== ${EXTEND/1/extension }campaign${EXTEND:+}: $NAME / $RUN_ID  (${#REPS[@]} centers x $(wc -w <<<"$TEMPS") temps) ==="
n_done=0; n_run=0; n_sub=0; n_block=0
for rep in "${REPS[@]}"; do
  i="$(basename "$rep" | sed 's/rep_//')"
  # require the prepped system before submitting any temperature for this center
  if [ ! -s "$rep/system.gro" ] || [ ! -s "$rep/system.top" ]; then
    echo "  rep_$i: system.{gro,top} missing -> run prep (prep_array.sl) first; skipping its temps"
    continue
  fi
  for T in $TEMPS; do
    dir="$rep/T_$T"; name="${PREFIX}_${NAME}_${i}_${T}"
    [ -d "$dir" ] || { echo "  $name: T dir missing (run setup.sh)"; continue; }

    if [ "$EXTEND" = "1" ] && [ ! -f "$dir/simulation.finished" ]; then
      n_block=$((n_block+1))
      echo "  $name: training run not finished -> SKIP (extend only completed runs)"
      continue
    fi
    if [ -f "$dir/$MARKER" ]; then
      n_done=$((n_done+1));  # finished
      continue
    fi
    if grep -qx "$name" <<< "$RUNNING"; then
      n_run=$((n_run+1)); echo "  $name: running/queued -> skip"
      continue
    fi
    # resubmit guard
    cnt_file="$dir/$CNTF"; cnt=0
    [ -f "$cnt_file" ] && cnt="$(cat "$cnt_file" 2>/dev/null || echo 0)"
    if [ "$cnt" -ge "$MAXRESUB" ]; then
      n_block=$((n_block+1)); echo "  $name: hit max-resubmit ($cnt>=$MAXRESUB) -> SKIP, investigate $dir"
      continue
    fi
    # submit (resumes from state_latest.chk if present)
    if [ "$DRYRUN" = "1" ]; then
      echo "  $name: WOULD submit (resubmit #$((cnt+1)))"
    else
      ( cd "$dir" && sbatch --job-name="$name" "$SCRIPT" >/dev/null )
      echo "$((cnt+1))" > "$cnt_file"
      echo "  $name: submitted (resubmit #$((cnt+1)))"
    fi
    n_sub=$((n_sub+1))
  done
done
echo "--- summary: finished=$n_done  running=$n_run  submitted=$n_sub  blocked=$n_block ---"
total=$(( ${#REPS[@]} * $(wc -w <<<"$TEMPS") ))
echo "    ($n_done/$total finished)"
[ "$n_sub" = "0" ] && [ "$n_run" = "0" ] && [ "$n_done" = "$total" ] && echo "=== CAMPAIGN COMPLETE ==="
