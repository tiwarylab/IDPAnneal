"""
hpsss_lib.py  --  shared building blocks for the HPS-SS coarse-grained generator.

The HPS-SS model (Rizuan et al., JCIM 2022) is a one-bead-per-residue coarse-
grained model with Ashbaugh-Hatch (hydropathy) pairwise interactions, Yukawa
electrostatics, and sequence-dependent angle and dihedral potentials that encode
secondary-structure propensity. Run here with HOOMD-blue (v2 API).

This module factors out the pieces the original script duplicated between its
equilibration and production runs: the force-field setup, the single-chain
system builder, and the sequence/parameter parsing.
"""

import numpy as np

# one-letter -> three-letter amino acid codes
ONE_TO_THREE = {
    'R': 'ARG', 'H': 'HIS', 'K': 'LYS', 'D': 'ASP', 'E': 'GLU',
    'S': 'SER', 'T': 'THR', 'N': 'ASN', 'Q': 'GLN', 'C': 'CYS',
    'U': 'SEC', 'G': 'GLY', 'P': 'PRO', 'A': 'ALA', 'V': 'VAL',
    'I': 'ILE', 'L': 'LEU', 'M': 'MET', 'F': 'PHE', 'Y': 'TYR', 'W': 'TRP',
}

BOND_LENGTH = 3.8          # CA-CA virtual bond (Angstrom)


# ---------------------------------------------------------------- parsing

def read_sequence(path):
    """Read a one-letter amino-acid sequence (ignoring comment lines and
    whitespace) and return the list of three-letter codes."""
    three = []
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            for ch in line.strip():
                if ch in ONE_TO_THREE:
                    three.append(ONE_TO_THREE[ch])
    if not three:
        raise ValueError(f"no amino acids parsed from {path}")
    return three


def read_forcefield(path):
    """Read the HPS-SS per-residue parameters (stats_module.dat) into a dict:
    {three_letter: [mass, charge, sigma, lambda, eps_d]} and the ordered key
    list (the HOOMD type order)."""
    aalist = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            tok = line.split()
            if tok:
                aalist[tok[0]] = np.asarray(tok[1:], dtype=float)
    return aalist, list(aalist)


def dihedral_types(seq_three, aalist):
    """Build the per-dihedral eps_d parameters with the original mixing rule
    (average of the eps_d of the residues spanning each dihedral), then collapse
    to the unique set of dihedral types. Returns (dihed_typeids, dihed_types,
    unique_eps_d) where unique_eps_d is [[type_index, eps_d_value], ...]."""
    eps = [aalist[name][4] for name in seq_three]       # per-residue eps_d
    ndih = len(seq_three) - 3

    # per-dihedral mixed eps_d (end dihedrals average 3 residues, interior 4)
    per_dih = []
    for n in range(ndih):
        i = [n, n + 1, n + 2, n + 3]
        if n == 0:
            val = (eps[i[0]] + eps[i[3]] + eps[i[3] + 1]) / 3
        elif n == ndih - 1:
            val = (eps[i[0] - 1] + eps[i[0]] + eps[i[3]]) / 3
        else:
            val = (eps[i[0] - 1] + eps[i[0]] + eps[i[3]] + eps[i[3] + 1]) / 4
        per_dih.append('%.6f' % val)

    # unique eps_d values -> dihedral type ids (preserving first-seen order)
    unique = []
    seen = {}
    for val in per_dih:
        if val not in seen:
            seen[val] = len(unique)
            unique.append([len(unique) + 1, val])   # 1-based type label
    typeids = [str(seen[val]) for val in per_dih]
    types = [str(u[0]) for u in unique]
    return typeids, types, unique


# ---------------------------------------------------------------- system

def build_single_chain(seq_three, aalist, aakeys, box_pad=50.0):
    """Build a HOOMD gsd Snapshot for a single linear chain with bonds, angles,
    and (SS) dihedrals. Returns the snapshot."""
    import gsd.hoomd
    chain_id = [aakeys.index(name) for name in seq_three]
    n = len(chain_id)

    # gsd renamed Snapshot -> Frame in newer versions; support both
    _Frame = getattr(gsd.hoomd, "Frame", None) or gsd.hoomd.Snapshot
    s = _Frame()
    s.particles.N = n
    s.particles.types = aakeys
    s.particles.typeid = chain_id
    s.particles.mass = [aalist[name][0] for name in seq_three]
    s.particles.charge = [aalist[name][1] for name in seq_three]
    s.particles.position = np.array(
        [(0, 0, (i - n // 2) * BOND_LENGTH) for i in range(n)], dtype=float)

    # bonds
    nb = n - 1
    s.bonds.N = nb
    s.bonds.types = ['1']
    s.bonds.typeid = [0] * nb
    s.bonds.group = np.array([[i, i + 1] for i in range(nb)], dtype=int)

    # angles
    na = n - 2
    s.angles.N = na
    s.angles.types = ['1']
    s.angles.typeid = [0] * na
    s.angles.group = np.array([[i, i + 1, i + 2] for i in range(na)], dtype=int)

    # dihedrals (secondary-structure)
    typeids, types, _ = dihedral_types(seq_three, aalist)
    nd = n - 3
    s.dihedrals.N = nd
    s.dihedrals.group = np.array([[i, i + 1, i + 2, i + 3] for i in range(nd)], dtype=int)
    s.dihedrals.typeid = typeids
    s.dihedrals.types = types

    box = BOND_LENGTH * n + box_pad
    s.configuration.dimensions = 3
    s.configuration.box = [box, box, box, 0, 0, 0]
    s.configuration.step = 0
    return s


# ---------------------------------------------------------------- force field

def ashbaugh_pot(r, rmin, rmax, epsilon, sigma, lam):
    """Ashbaugh-Hatch potential (hydropathy pairwise)."""
    rc = 2 ** (1 / 6) * sigma
    if r <= rc:
        vlj = 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        energy = vlj + (1 - lam) * epsilon
        force = (48 * epsilon * (sigma / r) ** 13 - 24 * epsilon * (sigma / r) ** 7) / sigma
    elif r <= 4 * sigma:
        vlj = 4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)
        energy = lam * vlj
        force = lam * (48 * epsilon * (sigma / r) ** 13 - 24 * epsilon * (sigma / r) ** 7) / sigma
    else:
        energy, force = 0.0, 0.0
    return (energy, force)


def bch_angle_pot(theta, e_alpha):
    """Secondary-structure angle potential (helix/extended two-basin)."""
    gamma, t_alpha, t_beta, k_a, k_b = 0.1, 1.6, 2.27, 106.4, 26.3
    V = -np.log(np.exp(-gamma * (k_a * (theta - t_alpha) ** 2 + e_alpha))
                + np.exp(-gamma * k_b * (theta - t_beta) ** 2)) / gamma
    T = ((-2 * gamma * k_a * (theta - t_alpha) * np.exp(-gamma * (e_alpha + k_a * (theta - t_alpha) ** 2))
          - 2 * gamma * k_b * (theta - t_beta) * np.exp(-gamma * k_b * (theta - t_beta) ** 2))
         / (gamma * (np.exp(-gamma * (e_alpha + k_a * (theta - t_alpha) ** 2))
                     + np.exp(-gamma * k_b * (theta - t_beta) ** 2))))
    return (V, T)


def dihed_angle_pot(theta, eps_d):
    """Secondary-structure dihedral potential (sequence-dependent eps_d)."""
    ka1, ka2, kb1, kb2 = 11.4, 0.15, 1.8, 0.65
    fa1, fa2, fb1, fb2 = 0.9, 1.02, -1.55, -2.5
    e0, e1, e2, pi = 0.27, 0.14, 0.4, np.pi
    Ua = (np.exp(-ka1 * (theta - fa1) ** 2 - eps_d)
          + np.exp(-ka2 * (theta - fa2) ** 4 + e0)
          + np.exp(-ka2 * (theta - fa2 + 2 * pi) ** 4 + e0))
    Ub = (np.exp(-kb1 * (theta - fb1) ** 2 + e1 + eps_d)
          + np.exp(-kb1 * (theta - fb1 - 2 * pi) ** 2 + e1 + eps_d)
          + np.exp(-kb2 * (theta - fb2) ** 4 + e2)
          + np.exp(-kb2 * (theta - fb2 - 2 * pi) ** 4 + e2))
    V = -np.log(Ua + Ub)
    T = ((-2 * ka1 * (theta - fa1) * np.exp(-eps_d - ka1 * (theta - fa1) ** 2)
          - 4 * ka2 * (theta - fa2) ** 3 * np.exp(e0 - ka2 * (theta - fa2) ** 4)
          - 4 * ka2 * (-fa2 + theta - 2 * pi) ** 3 * np.exp(e0 - ka2 * (-fa2 + theta - 2 * pi) ** 4)
          - 2 * kb1 * (theta - fb1) * np.exp(eps_d - kb1 * (theta - fb1) ** 2 + e1)
          - 2 * kb1 * (-fb1 + theta - 2 * pi) * np.exp(eps_d - kb1 * (-fb1 + theta - 2 * pi) ** 2 + e1)
          - 4 * kb2 * (theta - fb2) ** 3 * np.exp(e2 - kb2 * (theta - fb2) ** 4)
          - 4 * kb2 * (-fb2 + theta - 2 * pi) ** 3 * np.exp(e2 - kb2 * (-fb2 + theta - 2 * pi) ** 4))
         / (Ua + Ub))
    return (V, T)


def setup_pair_and_electrostatics(hoomd, nl, aalist, aakeys,
                                   epsilon=0.2, kappa=0.1, r_cut=35.0,
                                   yukawa_prefactor=4.150796, hps_shift=0.08,
                                   table_width=2 ** 10):
    """Set up the Ashbaugh-Hatch pair table + Yukawa electrostatics. Shared by
    both the equilibration and production runs (originally duplicated)."""
    nb = hoomd.md.pair.table(width=table_width, nlist=nl)
    for i in aakeys:
        for j in aakeys:
            lam = (aalist[i][3] - hps_shift + aalist[j][3] - hps_shift) / 2.0
            sigma = (aalist[i][2] + aalist[j][2]) / 2.0
            nb.pair_coeff.set(i, j, func=ashbaugh_pot, rmin=1e-3, rmax=r_cut,
                              coeff=dict(epsilon=epsilon, sigma=sigma, lam=lam))
    yukawa = hoomd.md.pair.yukawa(r_cut=0.0, nlist=nl)
    for i in aakeys:
        for j in aakeys:
            yukawa.pair_coeff.set(i, j,
                                  epsilon=aalist[i][1] * aalist[j][1] * yukawa_prefactor,
                                  kappa=kappa, r_cut=r_cut)
    return nb, yukawa


def setup_integrator(hoomd, dt, temperature_K, aamass, aakeys, seed=12341,
                     damping_ps=1.0):
    """Langevin integrator with per-type gamma (1/damping). Shared."""
    hoomd.md.integrate.mode_standard(dt=dt)
    kT = temperature_K * 0.0019872067
    integ = hoomd.md.integrate.langevin(group=hoomd.group.all(), kT=kT, seed=seed)
    for cnt, i in enumerate(aakeys):
        integ.set_gamma(i, gamma=aamass[cnt] / (damping_ps * 20.458149254195753))
    return integ
