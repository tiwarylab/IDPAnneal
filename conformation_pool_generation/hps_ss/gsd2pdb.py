#!/usr/bin/env python

import gsd.hoomd
import numpy as np

# ==============================
# Inputs (CLI)
# ==============================
import argparse
_ap = argparse.ArgumentParser(description="Convert an HPS-SS gsd frame to a CA-bead PDB")
_ap.add_argument("--gsd", default="system.gsd")
_ap.add_argument("--seq", required=True, help="three-letter sequence file (one code per line)")
_ap.add_argument("--out", default="hpsss_frame0.pdb")
_a = _ap.parse_args()
gsd_file = _a.gsd
seq_file = _a.seq
pdb_out  = _a.out

# ==============================
# Read sequence (three-letter codes)
# ==============================
def read_sequence(filename):
    seq = []
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if line:
                seq.append(line)
    return seq

seq = read_sequence(seq_file)

# ==============================
# Read GSD snapshot
# ==============================
with gsd.hoomd.open(gsd_file, mode="r") as f:
    s = f[0]

# ==============================
# Sanity checks
# ==============================
print("Particles in GSD :", s.particles.N)
print("Residues in seq :", len(seq))

if s.particles.N != len(seq):
    raise RuntimeError("ERROR: particle count != sequence length")

if s.bonds.N > 0 and len(s.bonds.types) == 0:
    raise RuntimeError("ERROR: bonds exist but s.bonds.types is empty")

# ==============================
# Write PDB
# ==============================
with open(pdb_out, "w") as out:

    # ---- atoms (1 CA bead per residue) ----
    for i in range(s.particles.N):
        x, y, z = s.particles.position[i]
        resname = seq[i]

        out.write(
            "ATOM  {:5d}  CA  {:>3s} A{:4d}    "
            "{:8.3f}{:8.3f}{:8.3f}  1.00  0.00           C\n"
            .format(i + 1, resname, i + 1, x, y, z)
        )

    # ---- bonds (for Chimera connectivity) ----
    if s.bonds.N > 0:
        for i, j in s.bonds.group:
            out.write(f"CONECT {i+1:5d}{j+1:5d}\n")

    out.write("END\n")

print(f"PDB written to: {pdb_out}")
