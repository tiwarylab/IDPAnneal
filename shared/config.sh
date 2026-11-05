# shared/config.sh -- per-user working config copies.
#
# Each module ships config/X.default.yaml (tracked) and reads config/X.yaml
# (gitignored). ensure_config creates the working copy from the default on
# first use, so a fresh clone works without any setup step, and edits to the
# working copy never show up in git status.
#
#   CFG="$MODULE/config/amino.yaml"
#   ensure_config "$CFG"
#
# record_config copies the config as-read next to a stage's output, so a result
# carries the settings that produced it:
#
#   record_config "$CFG" "$OUT/amino.used.yaml"
#
# Note: it records the file, not any values a module derives at runtime (e.g.
# CALVADOS N_save/steps, which are computed from sequence length).

ensure_config () {
    local work="$1"
    local def="${work%.yaml}.default.yaml"
    if [ ! -f "$work" ]; then
        [ -f "$def" ] || { echo "ERROR: no config at $work and no default at $def"; exit 1; }
        cp "$def" "$work"
        echo "[config] created $(basename "$work") from $(basename "$def") -- edit it to tune this module"
    fi
}

record_config () {
    local src="$1" dst="$2"
    [ -f "$src" ] || return 0
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst"
}
