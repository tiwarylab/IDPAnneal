#!/usr/bin/env python3
"""
Load each trajectory once instead of five times.

run_amino.py walked all 60 trajectories five separate times -- CV filter,
COLVAR write, correlation pruning, SPIB min/max, SPIB colvar write -- and each
pass re-read the NetCDF, re-ran make_molecules_whole() and re-superposed. For
Tau that is ~18 GB of reads from shared storage for data that fits in about
2 GB of memory.

A dict keyed by (center, temp) replaces the repeated loads. cache_trajs: false
in the config restores the old behaviour if memory is ever the constraint.

Also fixes mp.Pool(processes=mp.cpu_count()) in amino/amino.py, which reads the
node's core count rather than the SLURM allocation: on a 64-core node with
-n 4 it spawned 64 workers onto 4 cores.

Run from the repo root:  python3 cache_trajs.py
"""
import re

# --------------------------------------------------------------------------- #
# 1. run_amino.py -- a loader that caches
# --------------------------------------------------------------------------- #
f = "learning_thermodynamics/amino/run_amino.py"
s = open(f).read()

anchor = "    cv_fpt = cfg.get(\"cv_frames_per_traj\", 1000)"
assert s.count(anchor) == 1, "cv_fpt line not unique"
new = anchor + '''

    # Load each trajectory once: the stages below (CV filter, COLVAR write,
    # correlation pruning, SPIB scaling, SPIB colvars) all walk the same 60
    # trajectories, and re-reading them each time dominated the runtime.
    _traj_cache = {}
    _cache_on = bool(cfg.get("cache_trajs", True))
    def get_traj(i, T):
        if not _cache_on:
            rep_dir, trajs = byT[T][i]
            return load_traj(rep_dir, trajs, cfg.get("topology", "system.gro"),
                             keep_frames, stride=1, selection=SELE)
        key = (i, T)
        if key not in _traj_cache:
            rep_dir, trajs = byT[T][i]
            _traj_cache[key] = load_traj(rep_dir, trajs,
                                         cfg.get("topology", "system.gro"),
                                         keep_frames, stride=1, selection=SELE)
        return _traj_cache[key]'''
s = s.replace(anchor, new, 1)

# --------------------------------------------------------------------------- #
# 2. every load_traj call site -> get_traj
# --------------------------------------------------------------------------- #
pat = re.compile(
    r"[ \t]*rep_dir, trajs = byT\[T\]\[i\]\n"
    r"(?:[ \t]*#[^\n]*\n)*"
    r"[ \t]*(?P<var>t_full|t) = load_traj\(rep_dir, trajs,[^)]*\)"
    r"(?:[ \t]*#[^\n]*)?",
    re.M)

def sub(m):
    ind = re.match(r"[ \t]*", m.group(0)).group(0)
    return f"{ind}{m.group('var')} = get_traj(i, T)"

s, n = pat.subn(sub, s)
print(f"  replaced {n} load_traj call sites")
assert n == 5, f"expected 5 call sites, replaced {n} -- check manually"

open(f, "w").write(s)
import ast; ast.parse(s)
print(f"{f}: trajectories cached")

# --------------------------------------------------------------------------- #
# 3. amino.py -- respect the SLURM allocation
# --------------------------------------------------------------------------- #
f = "learning_thermodynamics/amino/amino/amino.py"
s = open(f).read()
old = "with mp.Pool(processes=mp.cpu_count()) as p:"
new = ("# cpu_count() is the node's core count, not this job's allocation;\n"
       "        # sched_getaffinity respects the cgroup SLURM puts us in\n"
       "        _ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') \\\n"
       "                else mp.cpu_count()\n"
       "        with mp.Pool(processes=_ncpu) as p:")
assert s.count(old) == 1, "mp.Pool line not unique"
s = s.replace(old, new, 1)
if not re.search(r"^import os$", s, re.M):
    s = s.replace("import multiprocessing as mp", "import os\nimport multiprocessing as mp", 1)
    print("  added: import os")
open(f, "w").write(s)
ast.parse(s)
print(f"{f}: pool sized from sched_getaffinity")

# --------------------------------------------------------------------------- #
# 4. document the flag
# --------------------------------------------------------------------------- #
for cfgf in ("learning_thermodynamics/config/amino.default.yaml",
             "learning_thermodynamics/config/amino.yaml"):
    try:
        s = open(cfgf).read()
        old = "cv_frames_per_traj: "
        i = s.index(old)
        eol = s.index("\n", i)
        s = s[:eol + 1] + ("cache_trajs: true                # hold the loaded trajectories in memory\n"
                           "                                 # (~2 GB for 60 x 4000 frames); false re-reads\n") + s[eol + 1:]
        open(cfgf, "w").write(s)
        print(f"{cfgf}: cache_trajs documented")
    except (ValueError, FileNotFoundError) as e:
        print(f"  SKIP {cfgf}: {e}")
