'''
  - Production run in OpenMM + cuPotential, files loaded from Gromacs (native reader).
  - The water-scaling NBFIX conversion lives in cupotential_convert.py; this script
    imports convert_to_cupotential and otherwise matches the stock run_production.py
    (arguments, reporters, checkpoint/restart, step-accounting).
  - 2 places to change for different systems: the gro/top load and pro = load(...).
  - `python run_production.py -h` for arguments; `--check` validates the LJ and exits.
  - MD_REASSIGN_VEL=1 (env): resample velocities after loading the restart state,
    so the NaN auto-restart loop can perturb a reproducible blow-up (currentStep kept).
'''

import argparse
import os
import re
import warnings

import openmm as mm
import openmm.app as app
import openmm.unit as u
from mdtraj import load, reporters

import nv_openmm_plugin as nv
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cupotential_convert import convert_to_cupotential, check_lj


def check_file(fname):
    '''Return a new numbered name if fname exists (e.g. traj1.nc -> traj2.nc).'''
    if os.path.isfile(fname):
        base, ext = fname.rsplit('.', 1)
        match = re.match(r'^(.*?)(\d+)$', base)
        prefix, num = match.group(1), match.group(2)
        fname = check_file(f"{prefix}{int(num)+1}.{ext}")
    return fname


if __name__ == '__main__':

    warnings.filterwarnings("ignore", message="Torsion with 0-periodicity is being omitted.*")

    parser = argparse.ArgumentParser(description='OpenMM + cuPotential production run')
    parser.add_argument('-t', '--runTime', type=float, default=1,
                        help='Simulation time in nanoseconds')
    parser.add_argument('-f', '--fileroot', type=str,
                        help='Name of the fileroot prepared in gromacs')
    parser.add_argument('-temp', type=float, default=300,
                        help='Temperature of the bath')
    parser.add_argument('-restart_type', type=str, choices=['checkpoint', 'state'],
                        default='checkpoint',
                        help='Restart from binary checkpoint or XML state.')
    parser.add_argument('--finished-marker', type=str, default='simulation.finished',
                        help='File touched on completion.')
    parser.add_argument('-restart_file', type=str, default=None,
                        help='optional restart filename; only used if state_latest.chk/xml absent')
    parser.add_argument('--check', action='store_true',
                        help='validate converted LJ against the tabulated force and exit')
    args = parser.parse_args()
    runTime = args.runTime
    fileroot = args.fileroot
    temperature = args.temp
    restart_type = args.restart_type
    restart_file = args.restart_file

    if args.check:
        check_lj(fileroot)
        raise SystemExit

    if os.environ.get('CUPOT_SELFCHECK', '1') == '1':
        rel = check_lj(fileroot)
        if rel > 1e-4:
            raise SystemExit(f'cuPotential LJ rebuild rel={rel:.2e} > 1e-4; set engine: stock')

    print('Loading Gromacs files ...')
    gro = app.GromacsGroFile('%s.gro' % fileroot)
    top = app.GromacsTopFile('%s.top' % fileroot,
                             periodicBoxVectors=gro.getPeriodicBoxVectors(),
                             includeDir='.')

    print('Creating OpenMM System ...')
    system = top.createSystem(nonbondedMethod=app.PME,
                              nonbondedCutoff=9.0 * u.angstroms,
                              constraints=app.HBonds,
                              hydrogenMass=1.5 * u.amu,
                              ewaldErrorTolerance=5e-4,
                              removeCMMotion=False)

    print('Converting nonbonded to cuPotential ...')
    convert_to_cupotential(system)

    integrator = nv.LangevinMiddleIntegrator(
        temperature * u.kelvin, 1.0 / u.picoseconds, 4.0 * u.femtoseconds,
        comFrequency=100)

    platform = mm.Platform.getPlatformByName('CUDA')
    properties = dict(Precision='mixed')
    sim = app.Simulation(top.topology, system, integrator, platform, properties)

    if restart_type == 'checkpoint':
        if restart_file is None:
            restart_file = 'state_latest.chk'
        elif os.path.isfile('state_latest.chk'):
            restart_file = 'state_latest.chk'
        os.system(f"cp {restart_file} state_backup.chk")
        print(f'Restarting from checkpoint: {restart_file}')
        sim.loadCheckpoint(restart_file)
    elif restart_type == 'state':
        if restart_file is None:
            restart_file = 'state_latest.xml'
        elif os.path.isfile('state_latest.xml'):
            restart_file = 'state_latest.xml'
        os.system(f"cp {restart_file} state_backup.xml")
        print(f'Restarting from XML state: {restart_file}')
        sim.loadState(restart_file)

    # NaN recovery: resample velocities on a flagged restart so a reproducible
    # high-T blow-up is perturbed, not reloaded. currentStep is preserved.
    if os.environ.get("MD_REASSIGN_VEL", "0") == "1":
        sim.context.setVelocitiesToTemperature(temperature * u.kelvin)
        print(f'[recover] velocities resampled at {temperature:.0f} K')

    state_reporter_output_file = check_file("thermo1.out")
    sim.reporters.append(
        app.StateDataReporter(state_reporter_output_file, 1000, step=True, potentialEnergy=True,
                              kineticEnergy=True, temperature=True, volume=True, separator='\t|\t',
                              density=True, speed=True))

    freq_save = 250000  # 250k x 4fs = 1 ns
    if os.environ.get("SAVE_WATER_DCD", "0") == "1":
        dcd_every_ns = float(os.environ.get("SAVE_WATER_DCD_NS", "10"))
        dcd_file_name = check_file("traj1.dcd")
        sim.reporters.append(app.DCDReporter(dcd_file_name, int(round(dcd_every_ns * 250000))))
        print(f'water DCD: ON, every {dcd_every_ns} ns -> {dcd_file_name}')
    else:
        print('water DCD: OFF (set SAVE_WATER_DCD=1 to enable)')

    pro = load('%s.gro' % fileroot)
    traj_file_name = check_file("traj1.nc")
    sim.reporters.append(reporters.NetCDFReporter(traj_file_name, int(0.05 * freq_save),
                                                  atomSubset=pro.topology.select("not water")))

    sim.reporters.append(app.CheckpointReporter('state_latest.chk', freq_save))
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

    target_steps = int(round(runTime * freq_save))
    if not os.path.isfile('production.started'):
        sim.currentStep = 0
        sim.context.setTime(0.0)                 # production-relative clock, not equil-offset
        sim.saveCheckpoint('state_latest.chk')   # persist 0-based state NOW, before any step runs
        open('production.started', 'w').close()
        print('First production start: counter + clock reset to 0 and checkpointed.')
    done_steps = sim.currentStep
    remaining = target_steps - done_steps
    print(f'Target {target_steps} steps ({runTime} ns); already {done_steps} done; '
          f'running {max(remaining,0)} more.')
    if remaining > 0:
        sim.step(remaining)
    else:
        print('Production target already reached from checkpoint; nothing to run.')

    sim.saveCheckpoint('state_latest.chk')
    if save_xml:
        sim.saveState('state_latest.xml')
    if sim.currentStep >= target_steps:
        os.system(f"touch {args.finished_marker}")
        print('Done!')
    else:
        print(f'WARNING: only {sim.currentStep}/{target_steps} steps reached; '
              f'NOT marking finished (short run -- will be resumed).')
