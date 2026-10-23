"""
helper.py  --  shared pre/post-processing for the IDPAnneal ensemble module.

All *logic* lives here. The orchestrator (run_module.sh) only sequences stages
and launches the stock tools (colabfold_batch, CALVADOS prepare/run,
convert_cg2all). This module:

  * derives the inputs each generator needs from a single FASTA
  * computes CALVADOS AUTO simulation length from sequence length
  * reshapes ColabFold per-model PDBs  -> AF2sample.dcd + AF2sample_top.pdb
  * prepares CALVADOS CG output for cg2all (centerDCD + fix_topology)
  * finalizes cg2all output           -> traj_AA.dcd + top_AA.pdb

cg2all itself is NOT run here (the orchestrator calls convert_cg2all); this
module does the step *before* it and the step *after* it.
"""

import os
import glob
import math
import argparse


# --------------------------------------------------------------------------- #
# FASTA / inputs
# --------------------------------------------------------------------------- #
def resolve_run_id(run_yaml, cli_run_id):
    """run_id precedence: CLI --run-id (incl. 'auto') > run file 'run_id' > 'default'.
    'auto' -> timestamp YYYYMMDD_HHMMSS."""
    import datetime
    rid = cli_run_id
    if not rid:
        rid = (_yaml_load(run_yaml).get("run_id") or "").strip() or None
    if not rid:
        rid = "default"
    if rid == "auto":
        rid = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return rid


def check_collision(stage_dir, force):
    """Return 'ok' to proceed, or print a warning and return 'stop'.
    stage_dir non-empty + not force -> stop. force -> clear it and proceed."""
    import shutil
    exists_nonempty = os.path.isdir(stage_dir) and any(os.scandir(stage_dir))
    if exists_nonempty and not force:
        print(f"[collision] {stage_dir} already has outputs. "
              f"Re-run with --force to replace this stage's outputs, or use a "
              f"different --run-id.")
        return "stop"
    if exists_nonempty and force:
        print(f"[collision] --force: clearing {stage_dir}")
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)
    return "ok"


def warn_downstream_stale(run_root, this_module):
    """If later-module output dirs exist under run_root, warn they may be stale."""
    order = ["conformation_pool", "clustering", "multitemp_aamd",
             "learning_thermodynamics", "generation_and_backmapping"]
    try:
        after = order[order.index(this_module) + 1:]
    except ValueError:
        return
    stale = [m for m in after if os.path.isdir(os.path.join(run_root, m))
             and any(os.scandir(os.path.join(run_root, m)))]
    if stale:
        print(f"[stale] downstream outputs may now be out of date (not deleted): "
              f"{', '.join(stale)}")


def read_fasta(fasta_path):
    """Return (name, sequence) from a single-record FASTA."""
    name, seq = None, []
    with open(fasta_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                name = line[1:].split()[0]
            else:
                seq.append(line)
    if name is None or not seq:
        raise ValueError(f"Not a valid single-record FASTA: {fasta_path}")
    return name, "".join(seq)


def make_colabfold_input(fasta_path, out_dir):
    """ColabFold just needs a FASTA in its working dir. Copy it there as
    <name>.fasta and return its path."""
    name, seq = read_fasta(fasta_path)
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{name}.fasta")
    with open(dst, "w") as fh:
        fh.write(f">{name}\n{seq}\n")
    return dst


def make_calvados_input(fasta_path, single_idr_src, work_dir):
    """Stage the CALVADOS single_IDR scaffolding into work_dir and write the
    sequence into input/idr.fasta (header must equal <name>, which is what
    `prepare.py --name <name>` expects). Returns the sequence name.
    Copies prepare.py + residues CSV from the installed example; does not
    touch the install."""
    import shutil
    name, seq = read_fasta(fasta_path)
    os.makedirs(os.path.join(work_dir, "input"), exist_ok=True)
    shutil.copy(os.path.join(single_idr_src, "prepare.py"),
                os.path.join(work_dir, "prepare.py"))
    shutil.copy(os.path.join(single_idr_src, "input", "residues_CALVADOS2.csv"),
                os.path.join(work_dir, "input", "residues_CALVADOS2.csv"))
    with open(os.path.join(work_dir, "input", "idr.fasta"), "w") as fh:
        fh.write(f">{name}\n{seq}\n")
    return name


# --------------------------------------------------------------------------- #
# CALVADOS AUTO length  (ColabCALVADOS rule; 10 fs timestep, always 1010 frames)
# --------------------------------------------------------------------------- #
def auto_steps(sequence):
    """Return (N_save, N_steps) for the AUTO simulation-length rule.

        N_res < 150 : N_save = 7000                 -> 70.7 ns
        N_res >= 150: N_save = ceil(3e-4 * N^2)*1000 -> quadratic
        N_steps = 1010 * N_save   (first 10 frames discarded downstream)
    """
    n = len(sequence)
    n_save = 7000 if n < 150 else int(math.ceil(3e-4 * n * n) * 1000)
    n_steps = 1010 * n_save
    return n_save, n_steps


def write_calvados_config(config_yaml_path, phys_params, n_save, n_steps):
    """Overwrite keys in a CALVADOS-generated config.yaml with the SI physical
    params (from calvados.yaml) plus AUTO steps/wfreq. Edits in place, line by
    line, leaving all other generated keys untouched."""
    overrides = {
        "temp": phys_params["temp"],
        "ionic": phys_params["ionic"],
        "pH": phys_params["pH"],
        "platform": phys_params["platform"],
        "steps": n_steps,
        "wfreq": n_save,
    }
    with open(config_yaml_path) as fh:
        lines = fh.readlines()
    seen = set()
    for i, line in enumerate(lines):
        key = line.split(":", 1)[0].strip()
        if key in overrides:
            lines[i] = f"{key}: {overrides[key]}\n"
            seen.add(key)
    missing = set(overrides) - seen
    if missing:
        raise KeyError(f"keys not found in {config_yaml_path}: {sorted(missing)}")
    with open(config_yaml_path, "w") as fh:
        fh.writelines(lines)


# --------------------------------------------------------------------------- #
# ColabFold postprocess:  per-model PDBs -> AF2sample.dcd + AF2sample_top.pdb
# AF2 output is already all-atom, so this branch needs NO cg2all.
# --------------------------------------------------------------------------- #
def af2_reshape(raw_dir, name, out_dir):
    import mdtraj as md
    os.makedirs(out_dir, exist_ok=True)

    rank1 = sorted(glob.glob(os.path.join(raw_dir, f"{name}_unrelaxed_rank_001_*.pdb")))
    if not rank1:
        raise FileNotFoundError(f"no rank_001 unrelaxed PDB in {raw_dir}")
    ref = md.load_pdb(rank1[0])
    top_out = os.path.join(out_dir, "AF2sample_top.pdb")
    ref.save_pdb(top_out)

    pdbs = sorted(glob.glob(os.path.join(raw_dir, f"{name}_unrelaxed_rank_*.pdb")))
    na = ref.n_atoms
    frames, bad = [], []
    for p in pdbs:
        f = md.load_pdb(p)
        (frames if f.n_atoms == na else bad).append((p, f))
    if bad:
        raise ValueError(f"{len(bad)} PDB(s) have a different atom count than "
                         f"rank_001 ({na}); cannot stack: "
                         f"{[os.path.basename(p) for p, _ in bad][:3]}...")
    traj = md.join([f for _, f in frames])
    dcd_out = os.path.join(out_dir, "AF2sample.dcd")
    traj.save_dcd(dcd_out)
    print(f"[af2_reshape] {traj.n_frames} conformers, {na} atoms -> "
          f"{dcd_out} (+ AF2sample_top.pdb)")
    return dcd_out, top_out


# --------------------------------------------------------------------------- #
# CALVADOS pre-cg2all:  centerDCD + fix_topology
#   raw <name>.dcd + top.pdb  ->  <name>_cg.dcd, <name>_cg.pdb, <name>_fixed_cg.pdb
# (discard first N frames, unwrap PBC, center; rename beads to CA for cg2all)
# --------------------------------------------------------------------------- #
def calvados_pre_cg2all(run_dir, name, discard):
    import mdtraj as md
    top = md.load_pdb(os.path.join(run_dir, "top.pdb"))
    n = top.n_atoms

    cgtop = md.Topology()
    ch = cgtop.add_chain()
    for atom in top.top.atoms:
        res = cgtop.add_residue(atom.residue.name, ch)
        cgtop.add_atom("CA", element=md.element.carbon, residue=res)
    for i in range(n - 1):
        cgtop.add_bond(cgtop.atom(i), cgtop.atom(i + 1))

    t = md.load_dcd(os.path.join(run_dir, f"{name}.dcd"), top=cgtop)[discard:]
    t = t.image_molecules(inplace=False,
                          anchor_molecules=[set(t.top.chain(0).atoms)],
                          make_whole=True)
    t.center_coordinates()
    t.xyz += t.unitcell_lengths[0, 0] / 2.0

    cg_dcd = os.path.join(run_dir, f"{name}_cg.dcd")
    cg_pdb = os.path.join(run_dir, f"{name}_cg.pdb")
    fixed_pdb = os.path.join(run_dir, f"{name}_fixed_cg.pdb")
    t.save_dcd(cg_dcd)
    t[0].save_pdb(cg_pdb)
    t.superpose(t, frame=0)[-1].save_pdb(fixed_pdb)
    print(f"[calvados_pre_cg2all] {t.n_frames} frames -> {cg_dcd} ; {fixed_pdb}")
    return fixed_pdb, cg_dcd


# --------------------------------------------------------------------------- #
# CALVADOS post-cg2all: validate / standardize the all-atom output.
# convert_cg2all already writes traj_AA.dcd + top_AA.pdb into cal_dir; this
# just verifies the pair loads and reports frames/atoms.
# --------------------------------------------------------------------------- #
def amber_standardize(in_dcd, in_pdb, out_dcd, out_pdb, minimize=False):
    """Re-topologize an ensemble under the amber14 force field so that both
    branches (AF2 heavy-atom; CALVADOS->cg2all all-atom-with-H) end up with the
    IDENTICAL atom set, names and order.

    For every frame: build an OpenMM Modeller from the amber14 topology,
    addHydrogens (pH 7.0) -> uniform Amber protonation. With minimize=True,
    also energy-minimize each frame (moves coordinates; off by default so the
    sampled geometry is preserved and only protonation is standardized).

    Writes a standardized trajectory (out_dcd) + topology (out_pdb). The two
    branches, run through this with the same ff, become atom-for-atom comparable.
    """
    import numpy as np
    import mdtraj as md
    from pdbfixer import PDBFixer
    from openmm.app import ForceField, Simulation, HBonds, NoCutoff
    from openmm import LangevinMiddleIntegrator, Platform
    from openmm.unit import kelvin, picosecond, picoseconds, nanometer

    ff = ForceField("amber14-all.xml")
    traj = md.load(in_dcd, top=in_pdb)

    def fix_frame(path):
        # PDBFixer adds missing heavy atoms (incl. terminal OXT) and builds
        # proper terminal residues, then adds amber-consistent hydrogens.
        fx = PDBFixer(filename=path)
        fx.findMissingResidues(); fx.missingResidues = {}
        fx.findMissingAtoms(); fx.addMissingAtoms()
        fx.addMissingHydrogens(7.0)
        return fx

    # standardized topology from frame 0 (identical atom set/order for all frames)
    traj[0].save_pdb("/tmp/_amber_ref.pdb")
    std_top_omm = fix_frame("/tmp/_amber_ref.pdb").topology
    n_std = std_top_omm.getNumAtoms()

    sim = None
    if minimize:
        system = ff.createSystem(std_top_omm, nonbondedMethod=NoCutoff,
                                 constraints=HBonds)
        integ = LangevinMiddleIntegrator(300*kelvin, 1/picosecond, 0.004*picoseconds)
        plat = None
        for name in ("CUDA", "OpenCL", "CPU"):
            try:
                plat = Platform.getPlatformByName(name); break
            except Exception:
                continue
        sim = Simulation(std_top_omm, system, integ, plat)

    out_xyz = np.empty((traj.n_frames, n_std, 3), dtype=np.float32)
    for i in range(traj.n_frames):
        traj[i].save_pdb("/tmp/_amber_frame.pdb")
        fx = fix_frame("/tmp/_amber_frame.pdb")
        pos = np.array(fx.positions.value_in_unit(nanometer))
        if minimize:
            sim.context.setPositions(fx.positions)
            sim.minimizeEnergy()
            pos = sim.context.getState(getPositions=True
                    ).getPositions(asNumpy=True).value_in_unit(nanometer)
        out_xyz[i] = pos

    std_traj = md.Trajectory(out_xyz, md.Topology.from_openmm(std_top_omm))

    # Canonical atom order: (residue index, atom name). Both branches carry the
    # same atom set after addH, so sorting both the same way makes atom
    # names+order identical across branches (not just the counts).
    order = sorted(range(std_traj.n_atoms),
                   key=lambda i: (std_traj.top.atom(i).residue.index,
                                  std_traj.top.atom(i).name))
    std_traj = std_traj.atom_slice(order)

    std_traj.save_dcd(out_dcd)
    std_traj[0].save_pdb(out_pdb)
    print(f"[amber_standardize] {std_traj.n_frames} frames, {std_traj.n_atoms} atoms "
          f"(minimize={minimize}) -> {out_dcd} (+ {os.path.basename(out_pdb)})")
    return out_dcd, out_pdb


def collect_outputs(base, rMSA_dir, cal_dir, which="all"):
    """Copy ONLY the final deliverables into a clean per-branch tree, layout (b):

        <base>/outputs/<rMSA_dir>/AF2sample.dcd  + AF2sample_top.pdb
        <base>/outputs/<cal_dir>/traj_AA.dcd     + top_AA.pdb

    Originals are left in place (copy, not move), so a stage can be rerun
    independently and intermediates remain for debugging.
    """
    import shutil
    import glob as _glob
    out_root = os.path.join(base, "outputs")

    def _copy(src, dst_dir, dst):
        if os.path.exists(src):
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy(src, os.path.join(dst_dir, dst))
            print(f"[collect_outputs] {dst} -> {dst_dir}")
        else:
            print(f"[collect_outputs] WARNING missing: {src}")

    if which in ("all", "colabfold"):
        # AF2 branch: one subfolder per MSA depth under AF2_rMSA/<tag>/
        for depth_dir in sorted(_glob.glob(os.path.join(base, rMSA_dir, "*"))):
            if not os.path.isdir(depth_dir):
                continue
            tag = os.path.basename(depth_dir)
            dst = os.path.join(out_root, rMSA_dir, tag)
            _copy(os.path.join(depth_dir, "AF2sample.dcd"), dst, "AF2sample.dcd")
            _copy(os.path.join(depth_dir, "AF2sample_top.pdb"), dst, "AF2sample_top.pdb")

    if which in ("all", "cg2all"):
        dst = os.path.join(out_root, cal_dir)
        _copy(os.path.join(base, cal_dir, "traj_AA.dcd"), dst, "traj_AA.dcd")
        _copy(os.path.join(base, cal_dir, "top_AA.pdb"), dst, "top_AA.pdb")

    return out_root


def clean_calvados(cal_dir, name):
    """Drop CALVADOS intermediates from cal_dir, keeping only:
      - traj_AA.dcd, top_AA.pdb        (all-atom deliverables)
      - <name>_cg.dcd, <name>_cg.pdb   (CG trajectory, for provenance/re-backmap)
    Removes the prepare.py scaffolding, the run subdir, data/, input/, configs.
    """
    import shutil
    keep = {"traj_AA.dcd", "top_AA.pdb", f"{name}_cg.dcd", f"{name}_cg.pdb"}
    # move the CG files up from the run subdir if they're nested there
    run_sub = os.path.join(cal_dir, name)
    for fn in (f"{name}_cg.dcd", f"{name}_cg.pdb"):
        src = os.path.join(run_sub, fn)
        dst = os.path.join(cal_dir, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
    removed = []
    for entry in os.listdir(cal_dir):
        if entry in keep:
            continue
        p = os.path.join(cal_dir, entry)
        try:
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            removed.append(entry)
        except OSError:
            pass
    print(f"[clean_calvados] kept {sorted(keep & set(os.listdir(cal_dir)))}; "
          f"removed {len(removed)} intermediate item(s)")


def finalize_cg2all(cal_dir):
    import mdtraj as md
    dcd = os.path.join(cal_dir, "traj_AA.dcd")
    pdb = os.path.join(cal_dir, "top_AA.pdb")
    if not (os.path.exists(dcd) and os.path.exists(pdb)):
        raise FileNotFoundError(f"expected {dcd} and {pdb} from cg2all")
    t = md.load(dcd, top=pdb)
    print(f"[finalize_cg2all] all-atom ensemble: {t.n_frames} frames, "
          f"{t.n_atoms} atoms -> {dcd} (+ top_AA.pdb)")
    return dcd, pdb


# --------------------------------------------------------------------------- #
# CLI dispatch (so the shell can call individual functions)
# --------------------------------------------------------------------------- #
def _yaml_load(path):
    import yaml
    with open(path) as fh:
        return yaml.safe_load(fh)


def msa_depths_from_run(run_yaml):
    """Depths come from the per-sequence run file: run['colabfold']['msa_depths'].
    Returns list of (max_seq, max_extra_seq, tag). Empty/missing -> [] (skip CF)."""
    r = _yaml_load(run_yaml)
    pairs = (r.get("colabfold") or {}).get("msa_depths") or []
    return [(int(a), int(b), f"{int(a)}_{int(b)}") for a, b in pairs]


def main():
    ap = argparse.ArgumentParser(description="IDPAnneal module helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("read-fasta")          # prints: NAME<TAB>SEQ
    p.add_argument("fasta")

    p = sub.add_parser("auto-steps")          # prints: N_save<TAB>N_steps<TAB>ns
    p.add_argument("fasta")

    p = sub.add_parser("make-colabfold-input")
    p.add_argument("fasta"); p.add_argument("out_dir")

    p = sub.add_parser("make-calvados-input")
    p.add_argument("fasta"); p.add_argument("single_idr_src"); p.add_argument("work_dir")

    p = sub.add_parser("write-calvados-config")
    p.add_argument("config_yaml"); p.add_argument("calvados_params_yaml")
    p.add_argument("fasta")

    p = sub.add_parser("af2-reshape")
    p.add_argument("raw_dir"); p.add_argument("name"); p.add_argument("out_dir")

    p = sub.add_parser("calvados-pre")
    p.add_argument("run_dir"); p.add_argument("name"); p.add_argument("discard", type=int)

    p = sub.add_parser("finalize-cg2all")
    p.add_argument("cal_dir")

    p = sub.add_parser("clean-calvados")
    p.add_argument("cal_dir"); p.add_argument("name")

    p = sub.add_parser("collect-outputs")
    p.add_argument("base"); p.add_argument("rMSA_dir"); p.add_argument("cal_dir")
    p.add_argument("which", nargs="?", default="all")

    p = sub.add_parser("amber-standardize")
    p.add_argument("in_dcd"); p.add_argument("in_pdb")
    p.add_argument("out_dcd"); p.add_argument("out_pdb")
    p.add_argument("--minimize", action="store_true")

    p = sub.add_parser("run-spec")     # prints: FASTA_ABSPATH<TAB>CGMD<TAB>NAME
    p.add_argument("run_yaml")

    p = sub.add_parser("resolve-run-id")   # prints the resolved run_id
    p.add_argument("run_yaml"); p.add_argument("cli_run_id", nargs="?", default="")

    p = sub.add_parser("check-collision")  # prints 'ok' or 'stop'
    p.add_argument("stage_dir"); p.add_argument("--force", action="store_true")

    p = sub.add_parser("warn-downstream")
    p.add_argument("run_root"); p.add_argument("this_module")

    p = sub.add_parser("run-msa-depths")  # prints one line per depth: "max_seq max_extra_seq tag"
    p.add_argument("run_yaml")

    a = ap.parse_args()

    if a.cmd == "read-fasta":
        n, s = read_fasta(a.fasta); print(f"{n}\t{s}")
    elif a.cmd == "auto-steps":
        _, s = read_fasta(a.fasta); ns, nst = auto_steps(s)
        print(f"{ns}\t{nst}\t{round(nst*1e-5,1)}")
    elif a.cmd == "make-colabfold-input":
        print(make_colabfold_input(a.fasta, a.out_dir))
    elif a.cmd == "make-calvados-input":
        print(make_calvados_input(a.fasta, a.single_idr_src, a.work_dir))
    elif a.cmd == "write-calvados-config":
        _, s = read_fasta(a.fasta)
        ns, nst = auto_steps(s)
        write_calvados_config(a.config_yaml, _yaml_load(a.calvados_params_yaml), ns, nst)
        print(f"setting params (N_save={ns}, steps={nst}) in {a.config_yaml}")
    elif a.cmd == "af2-reshape":
        af2_reshape(a.raw_dir, a.name, a.out_dir)
    elif a.cmd == "calvados-pre":
        calvados_pre_cg2all(a.run_dir, a.name, a.discard)
    elif a.cmd == "finalize-cg2all":
        finalize_cg2all(a.cal_dir)
    elif a.cmd == "clean-calvados":
        clean_calvados(a.cal_dir, a.name)
    elif a.cmd == "collect-outputs":
        collect_outputs(a.base, a.rMSA_dir, a.cal_dir, a.which)
    elif a.cmd == "amber-standardize":
        amber_standardize(a.in_dcd, a.in_pdb, a.out_dcd, a.out_pdb, minimize=a.minimize)
    elif a.cmd == "run-spec":
        import os as _os
        r = _yaml_load(a.run_yaml)
        rundir = _os.path.dirname(_os.path.abspath(a.run_yaml))
        fasta = _os.path.join(rundir, r["fasta"]) if not _os.path.isabs(r["fasta"]) else r["fasta"]
        cgmd = (r.get("cgmd") or "").strip()
        name, _ = read_fasta(fasta)
        print(f"{fasta}\t{cgmd}\t{name}")
    elif a.cmd == "run-msa-depths":
        for ms, mes, tag in msa_depths_from_run(a.run_yaml):
            print(f"{ms} {mes} {tag}")
    elif a.cmd == "resolve-run-id":
        print(resolve_run_id(a.run_yaml, a.cli_run_id))
    elif a.cmd == "check-collision":
        print(check_collision(a.stage_dir, a.force))
    elif a.cmd == "warn-downstream":
        warn_downstream_stale(a.run_root, a.this_module)


if __name__ == "__main__":
    main()
