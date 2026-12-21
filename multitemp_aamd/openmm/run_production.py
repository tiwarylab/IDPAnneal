'''
  - Production run in OpenMM with files loaded from Gromacs.
  - The simulation will be restarted from the equilibration step via loadCheckpoint().
  - Checkpoint will be save for restart.
  - 2 places should be changed to run on different systems:
        i)  gro = app.GromacsGroFile('filename.gro'); top = app.GromacsTopFile('filename.top', periodicBoxVectors=gro.getPeriodicBoxVectors(), includeDir='.')
        ii) pro = load('filename.gro')
  - quick check: `python run_omm.py -h` for input arguments
'''


import argparse
import os
import re
# OpenMM imports
import openmm as mm
import openmm.app as app
import openmm.unit as u

# MDTraj imports
from mdtraj import load, reporters

# This is to avoid millions of lines of warning that happens when gromacs gets converted to openmm. There are a couple of zero-periosicity torsion angle params in forcefield.itp and openmm is slightly afraid of that. Suppressing them for better debugging.
import warnings

def check_file(fname):
    '''
    Checks the existence of a file in the given pathway and gives a new file name
    filename format  - <string_identifier><int_identifier>.<extension>
    example filename - traj1.dcd
    '''
    if os.path.isfile(fname):
        base, ext = fname.rsplit('.', 1)
        match = re.match(r'^(.*?)(\d+)$', base)
        prefix, num = match.group(1), match.group(2)
        fname = f"{prefix}{int(num)+1}.{ext}"
        fname = check_file(fname)
    return fname

if __name__=='__main__':

    warnings.filterwarnings("ignore",message="Torsion with 0-periodicity is being omitted.*")


    parser = argparse.ArgumentParser(description='OpenMM production run')
    parser.add_argument('-t', '--runTime', type=float,
                        help='Simulation time in nanoseconds', default=1)
    parser.add_argument('-f', '--fileroot', type=str,
                        help='Name of the fileroot prepared in gromacs')
    parser.add_argument('-temp', type=float,
                        help='Temperature of the bath', default=300)

    parser.add_argument('-restart_type', type=str,
                        choices=['checkpoint', 'state'],
                        help='Restart from binary checkpoint or XML state.\nDefaults to state_latest.chk/xml if present, otherwise uses -restart_file.',
                        default='checkpoint')
    parser.add_argument('--finished-marker', type=str,
                        default='simulation.finished',
                        help='File touched on completion. extend.sl passes '
                             'extension.finished so the training marker is kept.')

    parser.add_argument('-restart_file', type=str,
                        help='optional restart filename; only used if state_latest.chk/xml is not present',
                        default=None)

    # parser.add_argument('-idx1', type=int,
    #                     help='previous index, e.g. traj0.nc', default=0)
    # parser.add_argument('-idx2', type=int,
    #                     help='current index, e.g. traj1.nc', default=1)


    args = parser.parse_args()
    runTime = args.runTime
    fileroot = args.fileroot
    # idx1 = args.idx1
    # idx2 = args.idx2
    temperature = args.temp
    restart_type = args.restart_type
    restart_file = args.restart_file


    # Load the Gromacs files
    print('Loading Gromacs files ...')
    gro = app.GromacsGroFile('%s.gro' % fileroot)
    top = app.GromacsTopFile('%s.top' % fileroot,
                             periodicBoxVectors=gro.getPeriodicBoxVectors(),
                             includeDir='.')

    # Create the OpenMM system
    print('Creating OpenMM System ...')
    system = top.createSystem(nonbondedMethod=app.PME,
                              nonbondedCutoff=9.0 * u.angstroms,
                              constraints=app.HBonds,
                              hydrogenMass=1.5 * u.amu)

    # # Add Pressure Coupling
    # system.addForce(mm.MonteCarloBarostat(1*u.bar, temperature*u.kelvin))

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

    if restart_type == 'checkpoint':

        # state_latest.chk always wins if present; -restart_file is only
        # used as a fallback when no explicit file was given, or when
        # state_latest.chk isn't there and the user gave one instead.
        if restart_file is None:
            restart_file = 'state_latest.chk'
        elif os.path.isfile('state_latest.chk'):
            restart_file = 'state_latest.chk'
        # else: restart_file stays as whatever was passed in via -restart_file

        # one-level safety backup (overwritten each restart, not accumulated)
        os.system(f"cp {restart_file} state_backup.chk")

        print(f'Restarting from checkpoint: {restart_file}')
        sim.loadCheckpoint(restart_file)

    elif restart_type == 'state':

        if restart_file is None:
            restart_file = 'state_latest.xml'
        elif os.path.isfile('state_latest.xml'):
            restart_file = 'state_latest.xml'
        # else: restart_file stays as whatever was passed in via -restart_file

        os.system(f"cp {restart_file} state_backup.xml")

        print(f'Restarting from XML state: {restart_file}')
        sim.loadState(restart_file)

    # Set up the reporters to report energies and coordinates every 100 steps
    state_reporter_output_file = check_file("thermo1.out")
    sim.reporters.append(
        app.StateDataReporter(state_reporter_output_file, 1000, step=True, potentialEnergy=True,
                              kineticEnergy=True, temperature=True, volume=True,separator='\t|\t',
                              density=True, speed=True)
    )

    # saving the whole system (WITH water) using DCDReporter from OMM.
    # Off by default -- the analysis pipeline uses the no-water .nc below, and the
    # full-system DCD is the dominant disk cost (~150x an .nc frame). Enable only
    # if you need solvent: SAVE_WATER_DCD=1, optional SAVE_WATER_DCD_NS for spacing.
    freq_save = 250000  # 250k x 4fs = 1000 ps = 1ns
    if os.environ.get("SAVE_WATER_DCD", "0") == "1":
        dcd_every_ns = float(os.environ.get("SAVE_WATER_DCD_NS", "10"))  # default 10 ns
        dcd_freq = int(round(dcd_every_ns * 250000))
        dcd_file_name = check_file("traj1.dcd")
        sim.reporters.append(app.DCDReporter(dcd_file_name, dcd_freq))
        print(f'water DCD: ON, every {dcd_every_ns} ns -> {dcd_file_name}')
    else:
        print('water DCD: OFF (set SAVE_WATER_DCD=1 to enable)')

    # using NetCDFReporter from mdtraj to select a subset of the system to write into the trajectory
    # freq_save2nc = int(0.05*freq_save)  # 250k x 0.05 x 4fs = 50 ps

    pro = load('%s.gro' % fileroot)
    traj_file_name = check_file("traj1.nc")
    sim.reporters.append(reporters.NetCDFReporter(traj_file_name, int(0.05 * freq_save), atomSubset=pro.topology.select("not water")))


    # Save the binary checkpoint every 1 ns (sufficient for restart).
    sim.reporters.append(app.CheckpointReporter('state_latest.chk', freq_save))
    # XML state is OFF by default (roughly doubles checkpoint storage; the .chk
    # alone restarts fine). Turn on with SAVE_XML_STATE=1 if you want the portable
    # XML state too.
    save_xml = os.environ.get("SAVE_XML_STATE", "0") == "1"
    if save_xml:
        sim.reporters.append(app.CheckpointReporter('state_latest.xml', freq_save, writeState=True))
        print('XML state: ON (state_latest.xml every 1 ns)')
    else:
        print('XML state: OFF (set SAVE_XML_STATE=1 to enable)')

    print('Output files ...')
    print(f'nc file name : {traj_file_name}')
    print(f'state reporter file name : {state_reporter_output_file}')
    print('\n\n')


    # Step accounting for production.
    #
    # The checkpoint we load may be EITHER the equilibration end state
    # (first production start) OR a production checkpoint (resume after
    # preemption). The equilibration run leaves its own steps in the counter,
    # which must NOT count toward the production target.
    #
    # So: on the FIRST production start we zero the step counter (production
    # counts from 0, independent of equilibration); on a RESUME we keep it
    # (currentStep tracks production progress). We distinguish the two with a
    # marker file 'production.started' that we create on first start.
    #
    # runTime is the TOTAL production target (ns). We run only the REMAINING
    # steps, so repeated preempt/requeue restarts converge to exactly runTime ns.
    target_steps = int(round(runTime * freq_save))
    if not os.path.isfile('production.started'):
        # first production start: discard equilibration's step count
        sim.currentStep = 0
        sim.context.setTime(0.0)                 # production-relative clock, not equil-offset
        sim.saveCheckpoint('state_latest.chk')   # persist 0-based state NOW, before any step runs
        open('production.started', 'w').close()
        print('First production start: step counter reset to 0 (equilibration '
              'steps excluded from the production target).')
    done_steps = sim.currentStep
    remaining = target_steps - done_steps
    print(f'Target {target_steps} steps ({runTime} ns); '
          f'already {done_steps} production steps done; running {max(remaining,0)} more.')
    if remaining > 0:
        sim.step(remaining)
    else:
        print('Production target already reached from checkpoint; nothing to run.')

    # Save the binary checkpoint at the end; XML only if enabled.
    sim.saveCheckpoint('state_latest.chk')
    if save_xml:
        sim.saveState('state_latest.xml')

    if sim.currentStep >= target_steps:
        os.system(f"touch {args.finished_marker}")
        print('Done!')
    else:
        print(f'WARNING: only {sim.currentStep}/{target_steps} steps reached; '
              f'NOT marking finished (short run -- will be resumed).')
