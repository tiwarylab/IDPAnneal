"""
run_hpsss.py  --  HPS-SS coarse-grained generator (module 1), config-driven.

Builds a single-chain HPS-SS system from a sequence, runs a short equilibration,
then a production run, writing a coarse-grained trajectory. All parameters come
from a YAML config (nothing hardcoded). Uses HOOMD-blue v2.

  python run_hpsss.py --config config/hpsss.yaml \
      --sequence <seq.dat> --out-dir <output dir>

The force field, system builder, and sequence parsing live in hpsss_lib.py; the
pair/electrostatics/integrator setup is shared between the equilibration and
production runs rather than duplicated.
"""

import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hpsss_lib as lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sequence", default=None, help="one-letter sequence file (overrides config)")
    ap.add_argument("--out-dir", default=None, help="output directory (overrides config)")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    seq_file = a.sequence or cfg["sequence"]
    out_dir = a.out_dir or cfg.get("out_dir", ".")
    os.makedirs(out_dir, exist_ok=True)

    # parameters (config, with the original defaults)
    ff_file = cfg.get("forcefield", os.path.join(HERE, "stats_module.dat"))
    temperature = float(cfg.get("temperature", 300))
    dt = float(cfg.get("dt_factor", 10)) * 0.020455814925   # fs
    fire_steps = int(cfg.get("fire_steps", 0))       # optional FIRE min before equil
    equil_steps = int(cfg.get("equil_steps", 100000))
    prod_steps = int(cfg.get("production_steps", 30000000))
    discard_steps = int(cfg.get("discard_steps", 0))   # burn-in steps not recorded
    seed = int(cfg.get("seed", 12341))
    box_pad = float(cfg.get("box_pad", 50.0))
    epsilon = float(cfg.get("pair_epsilon", 0.2))
    kappa = float(cfg.get("debye_kappa", 0.1))
    r_cut = float(cfg.get("r_cut", 35.0))
    damping_ps = float(cfg.get("damping_ps", 1.0))
    log_period = int(cfg.get("log_period", 10000))
    dump_period = int(cfg.get("dump_period", 10000))
    restart_period = int(cfg.get("restart_period", 10000))
    e_alpha = float(cfg.get("angle_e_alpha", 4.3))
    limit_hours = float(cfg.get("limit_hours", 48))

    import hoomd
    import hoomd.md
    import gsd.hoomd
    import gsd.pygsd

    # --- parse sequence + force field ---
    seq_three = lib.read_sequence(seq_file)
    aalist, aakeys = lib.read_forcefield(ff_file)
    aamass = [aalist[k][0] for k in aakeys]
    print(f"[hpsss] {len(seq_three)} residues; {len(aakeys)} types; T={temperature} K")

    # --- build initial single chain ---
    snap = lib.build_single_chain(seq_three, aalist, aakeys, box_pad=box_pad)
    start_gsd = os.path.join(out_dir, "start.gsd")
    with gsd.hoomd.open(name=start_gsd, mode="wb") as f:
        f.append(snap)

    _, _, unique_eps_d = lib.dihedral_types(seq_three, aalist)

    def _apply_min_ff():
        """Bonds + pair + electrostatics for FIRE minimization (no langevin)."""
        nl = hoomd.md.nlist.cell()
        harmonic = hoomd.md.bond.harmonic()
        harmonic.bond_coeff.set('1', k=20, r0=lib.BOND_LENGTH)
        nl.reset_exclusions(exclusions=['1-2', 'body'])
        lib.setup_pair_and_electrostatics(hoomd, nl, aalist, aakeys,
                                          epsilon=epsilon, kappa=kappa, r_cut=r_cut)

    def apply_forcefield(system, with_ss):
        """Bonds (+ angles/dihedrals if with_ss) + pair + electrostatics + integrator."""
        nl = hoomd.md.nlist.cell()
        harmonic = hoomd.md.bond.harmonic()
        harmonic.bond_coeff.set('1', k=20, r0=lib.BOND_LENGTH)
        if with_ss:
            ang = hoomd.md.angle.table(width=1000)
            ang.angle_coeff.set('1', func=lib.bch_angle_pot, coeff=dict(e_alpha=e_alpha))
            dih = hoomd.md.dihedral.table(width=1000)
            for tid, val in unique_eps_d:
                dih.dihedral_coeff.set(str(tid), func=lib.dihed_angle_pot,
                                       coeff=dict(eps_d=float(val)))
            nl.reset_exclusions(exclusions=['1-2', '1-3', '1-4', 'body'])
        else:
            nl.reset_exclusions(exclusions=['1-2', 'body'])
        lib.setup_pair_and_electrostatics(hoomd, nl, aalist, aakeys,
                                          epsilon=epsilon, kappa=kappa, r_cut=r_cut)
        lib.setup_integrator(hoomd, dt, temperature, aamass, aakeys,
                             seed=seed, damping_ps=damping_ps)

    # --- optional FIRE energy minimization (relaxes the initial linear chain) ---
    if fire_steps > 0:
        hoomd.context.initialize("--mode=cpu")
        hoomd.init.read_gsd(start_gsd)
        _apply_min_ff()
        fire = hoomd.md.integrate.mode_minimize_fire(dt=dt, ftol=0.1, Etol=1e-5)
        mn_gsd = os.path.join(out_dir, "min.gsd")
        hoomd.dump.gsd(mn_gsd, period=fire_steps, group=hoomd.group.all(),
                       truncate=True, dynamic=['property'])
        hoomd.run(fire_steps)
        start_gsd = mn_gsd        # equilibration continues from the minimized chain

    # --- equilibration (bonds + pair only, like the original short run) ---
    hoomd.context.initialize("--mode=cpu")
    hoomd.init.read_gsd(start_gsd)
    apply_forcefield(None, with_ss=False)
    short_gsd = os.path.join(out_dir, "short.gsd")
    hoomd.dump.gsd(short_gsd, period=1000, group=hoomd.group.all(),
                   truncate=True, dynamic=['property', 'momentum'])
    hoomd.run(equil_steps)

    # carry the last equilibrated frame into system.gsd (step reset to 0)
    last = gsd.hoomd.HOOMDTrajectory(gsd.pygsd.GSDFile(open(short_gsd, 'rb')))[-1]
    last.configuration.step = 0
    system_gsd = os.path.join(out_dir, "system.gsd")
    with gsd.hoomd.open(name=system_gsd, mode="wb") as f:
        f.append(last)

    # --- production (full SS force field: bonds + angles + dihedrals + pair) ---
    hoomd.context.initialize("--mode=cpu")
    hoomd.init.read_gsd(system_gsd)
    apply_forcefield(None, with_ss=True)
    root = os.path.join(out_dir, "Production")
    hoomd.analyze.log(filename=root + ".log",
                      quantities=['potential_energy', 'pair_table_energy',
                                  'pair_yukawa_energy', 'bond_harmonic_energy',
                                  'angle_table_energy', 'dihedral_table_energy',
                                  'pressure_xx', 'pressure_yy', 'pressure_zz',
                                  'temperature', 'lx', 'ly', 'lz'],
                      period=log_period, overwrite=True, header_prefix='#')
    hoomd.dump.gsd(os.path.join(out_dir, "restart_tmp1.gsd"), period=restart_period,
                   group=hoomd.group.all(), truncate=True, dynamic=['property', 'momentum'])
    hoomd.dump.gsd(os.path.join(out_dir, "restart_tmp2.gsd"), period=restart_period,
                   group=hoomd.group.all(), truncate=True, phase=restart_period * 50,
                   dynamic=['property', 'momentum'])

    # Optional burn-in: run the first discard_steps WITHOUT recording frames, then
    # enable the trajectory dump for the remaining window. With discard_steps=0 the
    # whole production is recorded (original behaviour).
    if discard_steps > 0:
        hoomd.run(discard_steps)        # burn-in (logged, but no trajectory frames)
    hoomd.dump.dcd(root + "_dump.dcd", period=dump_period,
                   group=hoomd.group.all(), overwrite=True)
    hoomd.run_upto(prod_steps, limit_hours=limit_hours)
    kept = (prod_steps - discard_steps) // dump_period
    print(f"[hpsss] done -> {out_dir} "
          f"(Production_dump.dcd: ~{kept} frames after {discard_steps}-step burn-in)")


if __name__ == "__main__":
    main()
