"""
run_equilibrate.py (OpenMM + cuPotential)
=========================================
Staged NVT equilibration for IDPAnneal multi-temperature MD, accelerated with the
cuPotential plugin. The water-scaling NBFIX conversion lives in
cupotential_convert.py; this script imports convert_to_cupotential and otherwise
matches the stock run_equilibrate.py (protocol, restraints, stage restart,
reporters, checkpoints). The positional-restraint CustomExternalForce is added
before conversion and left untouched (cuPotential only replaces the nonbonded).

Protocol:
  1. Minimization with heavy-atom restraints (5 kcal/mol/A^2).
  2. Heating 100 K -> target T in 50 K steps, 500 ps each (5 kcal/mol/A^2).
  3. 5 ns NVT at target T, reduced restraints (1 kcal/mol/A^2).
  4. 5 ns NVT at target T, no restraints.

Preemption: stage_equil.txt records the last completed stage (1-4);
state_latest.chk saved after each stage; completed stages skipped on restart;
state0.chk written on completion.
"""

import argparse
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import openmm as mm
import openmm.app as app
import openmm.unit as u
from mdtraj import load, reporters

import nv_openmm_plugin as nv
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cupotential_convert import convert_to_cupotential, check_lj

# --------------------------------------------------------------------------- #
# Args
# --------------------------------------------------------------------------- #
parser = argparse.ArgumentParser(description='OpenMM + cuPotential staged NVT equilibration')
parser.add_argument('-f', '--fileroot', type=str, required=True,
                    help='fileroot for <fileroot>.top and <fileroot>.gro')
parser.add_argument('-temp', '--temperature', type=float, default=300,
                    help='target temperature in K (default: 300)')
parser.add_argument('-t', '--runTime', type=float, default=10,
                    help='kept for compatibility; actual time is fixed by protocol')
args = parser.parse_args()
fileroot    = args.fileroot
temperature = args.temperature

# --------------------------------------------------------------------------- #
# Time-step and stage lengths
# --------------------------------------------------------------------------- #
DT_FS        = 4.0
STEPS_PER_NS = int(1e6 / DT_FS)         # 250 000 steps / ns
SAVE_FREQ    = STEPS_PER_NS             # checkpoint / traj every 1 ns
THERMO_FREQ  = 1000

HEAT_STEP_K  = 50.0
HEAT_NS      = 0.5
HEAT_STEPS   = int(HEAT_NS * STEPS_PER_NS)
REST5_STEPS  = 5 * STEPS_PER_NS
FREE5_STEPS  = 5 * STEPS_PER_NS

STAGE_FILE   = 'stage_equil.txt'

# --------------------------------------------------------------------------- #
# Stage-aware restart
# --------------------------------------------------------------------------- #
resume_stage = 0
if os.path.exists(STAGE_FILE):
    val = open(STAGE_FILE).read().strip()
    if val == 'done':
        print('Equilibration already complete (state0.chk exists). Exiting.')
        sys.exit(0)
    try:
        resume_stage = int(val)
        print(f'[restart] resuming after stage {resume_stage} (loading state_latest.chk)')
    except ValueError:
        resume_stage = 0

# --------------------------------------------------------------------------- #
# 1. Load GROMACS files
# --------------------------------------------------------------------------- #
if os.environ.get('CUPOT_SELFCHECK', '1') == '1':
    rel = check_lj(fileroot)
    if rel > 1e-4:
        raise SystemExit(f'cuPotential LJ rebuild rel={rel:.2e} > 1e-4; set engine: stock')

print('Loading GROMACS files...')
gro = app.GromacsGroFile(f'{fileroot}.gro')
top = app.GromacsTopFile(f'{fileroot}.top',
                         periodicBoxVectors=gro.getPeriodicBoxVectors(),
                         includeDir='.')

# --------------------------------------------------------------------------- #
# 2. Build the OpenMM system (NVT)
# --------------------------------------------------------------------------- #
print('Creating OpenMM system...')
system = top.createSystem(
    nonbondedMethod=app.PME,
    nonbondedCutoff=9.0 * u.angstroms,
    constraints=app.HBonds,
    hydrogenMass=1.5 * u.amu,
    ewaldErrorTolerance=5e-4,
    removeCMMotion=False,
)

# --------------------------------------------------------------------------- #
# 3. Positional restraints on protein heavy atoms (kheavy global parameter)
# --------------------------------------------------------------------------- #
AA = {'ALA','ASP','CYS','GLU','PHE','GLY','HIS','ILE','LYS','LEU',
      'MET','ARG','PRO','GLN','ASN','SER','THR','VAL','TRP','TYR'}

import re as _re
restraint = mm.CustomExternalForce('kheavy * periodicdistance(x, y, z, x0, y0, z0)^2')
restraint.addGlobalParameter('kheavy', 0.0)
restraint.addPerParticleParameter('x0')
restraint.addPerParticleParameter('y0')
restraint.addPerParticleParameter('z0')

heavy_indices = []
for res in top.topology.residues():
    if res.name in AA:
        for atom in res.atoms():
            if not _re.search(r'H', atom.name):
                pos = gro.positions[atom.index].value_in_unit(u.nanometers)
                restraint.addParticle(atom.index, pos)
                heavy_indices.append(atom.index)

system.addForce(restraint)
print(f'  positional restraints on {len(heavy_indices)} protein heavy atoms')

# --------------------------------------------------------------------------- #
# 3b. Convert nonbonded to cuPotential (restraint force is untouched)
# --------------------------------------------------------------------------- #
print('Converting nonbonded to cuPotential ...')
convert_to_cupotential(system)

def k_val(kcal):
    """kcal/mol/A^2 -> kJ/mol/nm^2 for OpenMM."""
    return (kcal * u.kilocalories_per_mole / u.angstroms**2).value_in_unit(
        u.kilojoules_per_mole / u.nanometers**2)

K5 = k_val(5.0)
K1 = k_val(1.0)
K0 = 0.0

# --------------------------------------------------------------------------- #
# 4. Integrator + simulation (start at 100 K)
# --------------------------------------------------------------------------- #
start_T = 100.0
integrator = nv.LangevinMiddleIntegrator(
    start_T * u.kelvin, 1.0 / u.picoseconds, DT_FS * u.femtoseconds, comFrequency=100)

platform   = mm.Platform.getPlatformByName('CUDA')
properties = {'Precision': 'mixed'}
sim = app.Simulation(top.topology, system, integrator, platform, properties)

# --------------------------------------------------------------------------- #
# 5. Set positions or load checkpoint
# --------------------------------------------------------------------------- #
sim.context.setPositions(gro.positions)
if resume_stage > 0 and os.path.exists('state_latest.chk'):
    sim.loadCheckpoint('state_latest.chk')
    print('  loaded state_latest.chk')

# --------------------------------------------------------------------------- #
# 6. Reporters
# --------------------------------------------------------------------------- #
sim.reporters.append(app.StateDataReporter(
    'thermo_equil.out', THERMO_FREQ,
    step=True, potentialEnergy=True, kineticEnergy=True,
    temperature=True, volume=True, density=True, speed=True))

pro = load(f'{fileroot}.gro')
sim.reporters.append(reporters.NetCDFReporter(
    'traj_equil.nc', SAVE_FREQ, atomSubset=pro.topology.select('not water')))
sim.reporters.append(app.CheckpointReporter('state_latest.chk', SAVE_FREQ))

# --------------------------------------------------------------------------- #
# 7. STAGE 1 - minimization (5 kcal/mol/A^2)
# --------------------------------------------------------------------------- #
if resume_stage < 1:
    print('\n--- Stage 1: minimization (heavy-atom restraints 5 kcal/mol/A^2) ---')
    sim.context.setParameter('kheavy', K5)
    sim.minimizeEnergy(maxIterations=1000)
    print(f'  Ep after minimization: {sim.context.getState(getEnergy=True).getPotentialEnergy()}')
    sim.saveCheckpoint('state_latest.chk')
    open(STAGE_FILE, 'w').write('1')
else:
    print('[restart] skipping stage 1 (already done)')
    sim.context.setParameter('kheavy', K5)

# --------------------------------------------------------------------------- #
# 8. STAGE 2 - heating 100 K -> target T (500 ps/step, 5 kcal/mol/A^2)
# --------------------------------------------------------------------------- #
if resume_stage < 2:
    print(f'\n--- Stage 2: heating {start_T:.0f} K -> {temperature:.0f} K '
          f'({HEAT_NS} ns / {HEAT_STEP_K:.0f} K step) ---')
    sim.context.setVelocitiesToTemperature(start_T * u.kelvin)
    T = start_T
    while T < temperature:
        T_next = min(T + HEAT_STEP_K, temperature)
        integrator.setTemperature(T_next * u.kelvin)
        sim.context.setVelocitiesToTemperature(T_next * u.kelvin)
        sim.step(HEAT_STEPS)
        print(f'  heated to {T_next:.0f} K | Ep = {sim.context.getState(getEnergy=True).getPotentialEnergy()}')
        T = T_next
    sim.saveCheckpoint('state_latest.chk')
    open(STAGE_FILE, 'w').write('2')
else:
    print('[restart] skipping stage 2 (already done)')
    integrator.setTemperature(temperature * u.kelvin)
    sim.context.setParameter('kheavy', K5)

# --------------------------------------------------------------------------- #
# 9. STAGE 3 - 5 ns NVT at target T, reduced restraints (1 kcal/mol/A^2)
# --------------------------------------------------------------------------- #
if resume_stage < 3:
    print(f'\n--- Stage 3: 5 ns NVT at {temperature:.0f} K (reduced restraints 1 kcal/mol/A^2) ---')
    sim.context.setParameter('kheavy', K1)
    sim.step(REST5_STEPS)
    print(f'  Ep after restrained NVT: {sim.context.getState(getEnergy=True).getPotentialEnergy()}')
    sim.saveCheckpoint('state_latest.chk')
    open(STAGE_FILE, 'w').write('3')
else:
    print('[restart] skipping stage 3 (already done)')
    sim.context.setParameter('kheavy', K1)

# --------------------------------------------------------------------------- #
# 10. STAGE 4 - 5 ns NVT at target T, no restraints
# --------------------------------------------------------------------------- #
if resume_stage < 4:
    print(f'\n--- Stage 4: 5 ns NVT at {temperature:.0f} K (no restraints) ---')
    sim.context.setParameter('kheavy', K0)
    sim.step(FREE5_STEPS)
    print(f'  Ep after free NVT: {sim.context.getState(getEnergy=True).getPotentialEnergy()}')
    sim.saveCheckpoint('state_latest.chk')
    open(STAGE_FILE, 'w').write('4')
else:
    print('[restart] skipping stage 4 (already done)')

# --------------------------------------------------------------------------- #
# 11. Final checkpoints
# --------------------------------------------------------------------------- #
sim.currentStep = 0                 # hand production a clean, 0-based checkpoint
sim.context.setTime(0.0)
sim.saveCheckpoint('state_latest.chk')
sim.saveCheckpoint('state0.chk')
open(STAGE_FILE, 'w').write('done')
print('\nDone! state_latest.chk + state0.chk written')
print('Ready for run_production.py')
