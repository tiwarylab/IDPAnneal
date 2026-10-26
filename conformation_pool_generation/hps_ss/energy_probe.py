"""
energy_probe.py  --  evaluate the cleaned HPS-SS production force field on a given
system.gsd and print the step-0 energies. Used to verify the refactor reproduces
the original force field exactly, on an identical structure (removing the
equilibration-stochasticity variable).

  python energy_probe.py --config config/hpsss.yaml --sequence <seq> --system <system.gsd>
"""

import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hpsss_lib as lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--system", required=True, help="system.gsd to evaluate")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    ff_file = cfg.get("forcefield", os.path.join(HERE, "stats_module.dat"))
    temperature = float(cfg.get("temperature", 300))
    dt = float(cfg.get("dt_factor", 10)) * 0.020455814925
    seed = int(cfg.get("seed", 12341))
    epsilon = float(cfg.get("pair_epsilon", 0.2))
    kappa = float(cfg.get("debye_kappa", 0.1))
    r_cut = float(cfg.get("r_cut", 35.0))
    damping_ps = float(cfg.get("damping_ps", 1.0))
    e_alpha = float(cfg.get("angle_e_alpha", 4.3))

    import hoomd
    import hoomd.md

    seq_three = lib.read_sequence(a.sequence)
    aalist, aakeys = lib.read_forcefield(ff_file)
    aamass = [aalist[k][0] for k in aakeys]
    _, _, unique_eps_d = lib.dihedral_types(seq_three, aalist)

    hoomd.context.initialize("--mode=cpu")
    hoomd.init.read_gsd(a.system)

    # full production force field (bonds + angles + dihedrals + pair + electrostatics)
    nl = hoomd.md.nlist.cell()
    harmonic = hoomd.md.bond.harmonic()
    harmonic.bond_coeff.set('1', k=20, r0=lib.BOND_LENGTH)
    ang = hoomd.md.angle.table(width=1000)
    ang.angle_coeff.set('1', func=lib.bch_angle_pot, coeff=dict(e_alpha=e_alpha))
    dih = hoomd.md.dihedral.table(width=1000)
    for tid, val in unique_eps_d:
        dih.dihedral_coeff.set(str(tid), func=lib.dihed_angle_pot, coeff=dict(eps_d=float(val)))
    nl.reset_exclusions(exclusions=['1-2', '1-3', '1-4', 'body'])
    lib.setup_pair_and_electrostatics(hoomd, nl, aalist, aakeys,
                                      epsilon=epsilon, kappa=kappa, r_cut=r_cut)
    lib.setup_integrator(hoomd, dt, temperature, aamass, aakeys,
                         seed=seed, damping_ps=damping_ps)

    log = hoomd.analyze.log(filename=None,
                            quantities=['potential_energy', 'pair_table_energy',
                                        'pair_yukawa_energy', 'bond_harmonic_energy',
                                        'angle_table_energy', 'dihedral_table_energy'],
                            period=1)
    hoomd.run(0)  # evaluate at step 0 (no integration)
    print("=== cleaned force field, step-0 energies on", os.path.basename(a.system), "===")
    for q in ['potential_energy', 'pair_table_energy', 'pair_yukawa_energy',
              'bond_harmonic_energy', 'angle_table_energy', 'dihedral_table_energy']:
        print(f"  {q:24s} = {log.query(q):.6f}")


if __name__ == "__main__":
    main()
