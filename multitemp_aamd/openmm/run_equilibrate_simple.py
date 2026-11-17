'''
  - Ater preparing the system in Gromacs, run 50ns equilibration simulation in OpenMM to make sure the files loaded from Gromacs work properly.
  - Checkpoint will be save for production run.
  - 2 places should be changed to run on different systems:
        i)  gro = app.GromacsGroFile('filename.gro'); top = app.GromacsTopFile('filename.top', periodicBoxVectors=gro.getPeriodicBoxVectors(), includeDir='.')
        ii) pro = load('filename.gro')
'''


import argparse

import warnings
warnings.filterwarnings("ignore")

# OpenMM imports
import openmm as mm
import openmm.app as app
import openmm.unit as u

# MDTraj imports
from mdtraj import load, reporters

parser = argparse.ArgumentParser(description='OpenMM equilibration run')
parser.add_argument('-t', '--runTime', type=float,
                    help='simulation time in ns', default=1)
parser.add_argument('-f', '--fileroot', type=str,
                    help='name of the fileroot prepared in gromacs')
parser.add_argument('-temp', '--temperature', type=float,
                    help='temp in K', default=300)

args = parser.parse_args()
runTime = args.runTime
fileroot = args.fileroot
temperature = args.temperature

# Load the Gromacs files
print('Loading Gromacs files...')
gro = app.GromacsGroFile('%s.gro' % fileroot)
top = app.GromacsTopFile('%s.top' % fileroot,
                         periodicBoxVectors=gro.getPeriodicBoxVectors(),
                         includeDir='.')

# Create the OpenMM system
print('Creating OpenMM System')
system = top.createSystem(nonbondedMethod=app.PME,
                          nonbondedCutoff=9.0 * u.angstroms,
                          constraints=app.HBonds,
                          hydrogenMass=1.5 * u.amu,
                          )

# Create the integrator to do Langevin dynamics
integrator = mm.LangevinMiddleIntegrator(
    temperature * u.kelvin,       # Temperature of heat bath
    1.0 / u.picoseconds,  # Friction coefficient
    4.0 * u.femtoseconds,  # Time step
)

# Define the platform to use; CUDA, OpenCL, CPU, or Reference.
# Or do not specify the platform to use the default (fastest) platform
platform = mm.Platform.getPlatformByName('CUDA')
# Use mixed single/double precision
properties = dict(CudaPrecision='mixed')

# Create the Simulation object
sim = app.Simulation(top.topology, system, integrator, platform, properties)

# Set the particle positions
sim.context.setPositions(gro.positions)

# Print potential energy at time=0
state = sim.context.getState(getEnergy=True, getForces=True)
print(state.getPotentialEnergy())

# Minimize the energy
print('Minimizing energy')
sim.minimizeEnergy(maxIterations=500)

# Set up the reporters to report energies and coordinates every 100 steps
sim.reporters.append(
    app.StateDataReporter('thermo0.out', 1000, step=True, potentialEnergy=True,
                          kineticEnergy=True, temperature=True, volume=True,
                          density=True, speed=True)
)

# saving the whole system usning DCDReporter from OMM
freq_save = 250000  # 250k x 4fs = 1000 ps = 1ns
# no full-system DCD: the protein-only .nc is what gets read, and the
# DCD was ~13 MB per directory that nothing used

# using NetCDFReporter from mdtraj to select a subset of the system to write into the trajectory
# freq_save2nc = 50000    # 50k x 4fs = 200 ps
pro = load('%s.gro' % fileroot)
sim.reporters.append(reporters.NetCDFReporter(
    'traj0.nc', 0.2 * freq_save, atomSubset=pro.topology.select("not water")))


# Save the checkpoint every 1ns
sim.reporters.append(app.CheckpointReporter('checkpnt0.chk', 250000))

# Save XML state every 1ns
sim.reporters.append(app.CheckpointReporter(
    'state_checkpnt0.xml', 250000, writeState=True))

# Run production
print('Running dynamics')

sim.step(runTime * freq_save)

# Save the checkpoint at the end of the simulation
sim.saveCheckpoint('state0.chk')
# Save state at end as well !
sim.saveState('state0.xml')

print('Done!')
