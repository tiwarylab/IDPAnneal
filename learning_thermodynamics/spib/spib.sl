#!/bin/bash
#SBATCH --job-name=spib_screen
#SBATCH --partition=beacon
#SBATCH --qos=default
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --time=1-23:59:59
#SBATCH --output=slurm.out
#SBATCH --error=slurm.err
# Train and analyse each SPIB screening directory in turn (one lag or beta per
# dir), then write a dt|states (or beta|states) summary. run_spib.sh fills the
# placeholders and submits this from the SPIB output dir.
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/mamba_cache_${SLURM_JOB_ID:-$$}"   # per-job micromamba lockfile
mkdir -p "$XDG_CACHE_HOME"
trap 'rm -rf "$XDG_CACHE_HOME"' EXIT
set -uo pipefail
MM=__MM__; SENV=__SPIB_ENV__; SPIB_SRC=__SPIB_SRC__; ANALYZE=__ANALYZE__
DO_ANALYSIS=__DO_ANALYSIS__; DO_BETA=__DO_BETA__; OUT=__OUT__
export PYTHONUNBUFFERED=1
cd "${SLURM_SUBMIT_DIR:-$OUT}"
echo "Node: $(hostname)"; nvidia-smi

# refuse a node whose GPU cannot create a context before the hours of training.
PROBE="${IDPANNEAL_ROOT:?set IDPANNEAL_ROOT}/shared/gpu_probe.sh"
if [ -f "$PROBE" ]; then . "$PROBE"; gpu_probe_or_exit "$MM" "$SENV" torch; fi

lag_of () {   # read the single lag from a config.ini (for beta-scan figure titles)
  "$MM" run -p "$SENV" python -c \
    "import configparser,json;c=configparser.ConfigParser(allow_no_value=True);c.optionxform=str;c.read('$1');print(json.loads(c.get('Model Parameters','dt'))[0])"
}

process_screen () {   # $1 = screen root dir, $2 = label (dt|beta)
  local root="$1" label="$2" d tag key ns sc
  [ -d "$root" ] || return 0
  local summary="$root/summary.txt"
  printf '%s\tstates\n' "$label" > "$summary"
  while IFS= read -r d; do
    [ -d "$d" ] || continue
    tag="$(basename "$d")"; key="${tag#${label}_}"
    echo "=== train $tag ==="
    ( cd "$d" && "$MM" run -p "$SENV" python "$SPIB_SRC/test_model_advanced.py" -config config.ini )
    if [ "$DO_ANALYSIS" = "1" ]; then
      ns="$key"; [ "$label" = "beta" ] && ns="$(lag_of "$d/config.ini")"
      "$MM" run -p "$SENV" python "$ANALYZE" --spib-out "$d" --dt-frames "$ns" \
        || echo "  analyze failed for $tag"
    fi
    sc="$(awk '/non_zero_states/{print $2}' "$d/state_count.txt" 2>/dev/null | head -1)"
    printf '%s\t%s\n' "$key" "${sc:-NA}" >> "$summary"
  done < <(ls -d "$root/${label}_"*/ 2>/dev/null | sort -V)
  echo "wrote $summary"
}

process_screen "$OUT/screening_dt" dt
[ "$DO_BETA" = "1" ] && process_screen "$OUT/screening_beta" beta
echo "=== SPIB screening done ==="
