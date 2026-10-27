"""
backmap_hpsss.py  --  prepare an HPS-SS coarse-grained trajectory for cg2all
backmapping to all-atom, mirroring the CALVADOS -> cg2all flow in module 1.

HPS-SS is a Calpha-based one-bead-per-residue model, so the same cg2all model
(CalphaBasedModel) used for CALVADOS applies. This script does the pre-cg2all
preparation: build a CA-named topology from the sequence, load the production
DCD, unwrap/center, and write the fixed-topology PDB + CG DCD that cg2all reads.
It then prints the exact convert_cg2all command to run (the cg2all tool lives in
its own env, run by the orchestrator).

  python backmap_hpsss.py --sequence <seq> --dcd Production_dump.dcd \
      --out-dir <dir> [--name hpsss]

Produces  <dir>/<name>_fixed_cg.pdb  and  <dir>/<name>_cg.dcd  for:
  convert_cg2all -p <name>_fixed_cg.pdb -d <name>_cg.dcd \
      -o traj_AA.dcd -opdb top_AA.pdb --cg CalphaBasedModel --device cpu
"""

import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hpsss_lib as lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True, help="one-letter sequence file")
    ap.add_argument("--dcd", required=True, help="HPS-SS production DCD (Production_dump.dcd)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="hpsss")
    ap.add_argument("--discard", type=int, default=0,
                    help="discard this many leading frames before backmapping "
                         "(discard_first_nframes), matching the CALVADOS flow")
    a = ap.parse_args()
    import mdtraj as md

    os.makedirs(a.out_dir, exist_ok=True)
    seq_three = lib.read_sequence(a.sequence)
    n = len(seq_three)

    # build the CA-named CG topology (cg2all CalphaBasedModel expects CA beads)
    cgtop = md.Topology()
    ch = cgtop.add_chain()
    for resname in seq_three:
        res = cgtop.add_residue(resname, ch)
        cgtop.add_atom("CA", element=md.element.carbon, residue=res)
    for i in range(n - 1):
        cgtop.add_bond(cgtop.atom(i), cgtop.atom(i + 1))

    # load the production DCD against that topology, unwrap + center
    t = md.load_dcd(a.dcd, top=cgtop)
    if a.discard:
        t = t[a.discard:]
    if t.unitcell_lengths is not None:
        t = t.image_molecules(inplace=False,
                              anchor_molecules=[set(t.top.chain(0).atoms)],
                              make_whole=True)
        t.center_coordinates()
        t.xyz += t.unitcell_lengths[0, 0] / 2.0
    else:
        t.center_coordinates()

    cg_dcd = os.path.join(a.out_dir, f"{a.name}_cg.dcd")
    cg_pdb = os.path.join(a.out_dir, f"{a.name}_cg.pdb")
    fixed_pdb = os.path.join(a.out_dir, f"{a.name}_fixed_cg.pdb")
    t.save_dcd(cg_dcd)
    t[0].save_pdb(cg_pdb)
    t.superpose(t, frame=0)[-1].save_pdb(fixed_pdb)
    print(f"[hpsss_pre_cg2all] {t.n_frames} frames -> {cg_dcd}")
    print(f"[hpsss_pre_cg2all] fixed topology -> {fixed_pdb}")
    print()
    print("Next (in the cg2all env):")
    print(f"  convert_cg2all -p {fixed_pdb} -d {cg_dcd} \\")
    print(f"    -o {os.path.join(a.out_dir, 'traj_AA.dcd')} "
          f"-opdb {os.path.join(a.out_dir, 'top_AA.pdb')} \\")
    print(f"    --cg CalphaBasedModel --device cpu")


if __name__ == "__main__":
    main()
