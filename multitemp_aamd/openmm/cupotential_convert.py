"""cuPotential conversion for amber03ws-type (water-scaling NBFIX) force fields.

A GROMACS topology with nonbond_params loads in OpenMM as a tabulated
CustomNonbondedForce (acoef/bcoef), which cuPotential cannot accelerate. This
module rebuilds that Lennard-Jones interaction as an analytic custom force and
fuses it with Coulomb into one nv.NonbondedForce.

The rebuild uses a uniform multiplicative lambda for the hub (water-protein)
scaling - the efficient encoding - detected automatically from the table, plus
explicit per-pair A/B corrections for any remaining overrides (e.g. ion pairs
whose C6 and C12 scale differently). LJ energy is reproduced to single-precision
roundoff.

    from cupotential_convert import convert_to_cupotential
    convert_to_cupotential(system)                 # NVT, in place, before Simulation
    convert_to_cupotential(system, box_safety=1.15)  # NPT (active barostat)

    from cupotential_convert import check_lj
    check_lj('system')                             # validate: tabulated vs analytic LJ
"""
import numpy as np
import openmm as mm


def _index_of(system, type_name):
    for i, f in enumerate(system.getForces()):
        if type(f).__name__ == type_name:
            return i
    return None


def _build_cutoff(cnb):
    """From a tabulated acoef/bcoef CustomNonbondedForce, return (expression,
    parameterNames, particleParameters) for the equivalent analytic LJ:
    LB * (1 + (lam-1)*hub-indicator) + explicit terms for non-uniform overrides."""
    n = cnb.getTabulatedFunction(0).getFunctionParameters()[0]
    # OpenMM stores acoef = sqrt(C12); square it to recover C12. bcoef = C6.
    c12 = np.reshape(cnb.getTabulatedFunction(0).getFunctionParameters()[2], (n, n)) ** 2
    c6 = np.reshape(cnb.getTabulatedFunction(1).getFunctionParameters()[2], (n, n))
    d12, d6 = np.diag(c12), np.diag(c6)
    sig = np.where(d6 > 0, (d12 / np.where(d6 > 0, d6, 1)) ** (1 / 6), 0.1)
    eps = np.where(d12 > 0, d6 ** 2 / (4 * np.where(d12 > 0, d12, 1)), 0.0)
    s = (sig[:, None] + sig[None, :]) / 2
    e = np.sqrt(np.outer(eps, eps))
    lb12, lb6 = 4 * e * s ** 12, 4 * e * s ** 6

    # pairs whose table entry deviates from Lorentz-Berthelot
    I, J = np.nonzero(np.triu(
        ~(np.isclose(c12, lb12, rtol=1e-6, atol=0) & np.isclose(c6, lb6, rtol=1e-6, atol=0)), 1))
    hub = int(np.bincount(np.r_[I, J]).argmax()) if len(I) else 0
    r6 = c6[I, J] / np.where(lb6[I, J] > 0, lb6[I, J], 1)
    r12 = c12[I, J] / np.where(lb12[I, J] > 0, lb12[I, J], 1)

    # uniform scaling = the median hub ratio; a pair joins it only if BOTH C6 and
    # C12 match that single lambda (so ion pairs with r6 != r12 fall out to explicit)
    has_hub = (I == hub) | (J == hub)
    lam = float(np.median(r6[has_hub])) if has_hub.any() else 1.0
    scaled = has_hub & np.isclose(r6, lam) & np.isclose(r12, lam)

    g = np.zeros(n)                       # 1 for the non-hub partner of each scaled pair
    g[np.where(I == hub, J, I)[scaled]] = 1
    wt = (np.arange(n) == hub).astype(float)
    xt = sorted(set(I[~scaled]) | set(J[~scaled]))   # types needing explicit terms

    expr = f'4*e*((s/r)^12-(s/r)^6)*(1+{lam - 1:.10g}*(g1*w2+g2*w1))'
    for i, j in zip(I[~scaled], J[~scaled]):
        a, b = xt.index(i), xt.index(j)
        expr += (f' + (x{a}1*x{b}2+x{b}1*x{a}2)*'
                 f'({c12[i, j] - lb12[i, j]:.10g}/r^12-({c6[i, j] - lb6[i, j]:.10g})/r^6)')
    expr += '; s=0.5*(sig1+sig2); e=sqrt(eps1*eps2)'

    ty = np.array([int(cnb.getParticleParameters(p)[0])
                   for p in range(cnb.getNumParticles())])
    rows = np.column_stack(
        [sig[ty], eps[ty], g[ty], wt[ty]] + [ty == x for x in xt]).astype(float).tolist()
    names = ['sig', 'eps', 'g', 'w'] + [f'x{k}' for k in range(len(xt))]
    return expr, names, rows


def convert_to_cupotential(system, box_safety=None):
    """Fuse Coulomb + analytic LJ into one nv.NonbondedForce, in place, and drop
    the CMMotionRemover. Pass box_safety (e.g. 1.15) for an NPT barostat; leave
    None for NVT."""
    import nv_openmm_plugin as nv
    i_nb = _index_of(system, 'NonbondedForce')
    i_cnb = _index_of(system, 'CustomNonbondedForce')
    nb = system.getForce(i_nb)
    fused = nv.NonbondedForce(nb, box_safety) if box_safety else nv.NonbondedForce(nb)
    if i_cnb is not None:
        expr, names, rows = _build_cutoff(system.getForce(i_cnb))
        fused.setCutoffInteraction(expression=expr, parameterNames=names,
                                   particleParameters=rows, tailCorrection=True)
        for idx in sorted((i_nb, i_cnb), reverse=True):
            system.removeForce(idx)
    else:
        system.removeForce(i_nb)   # no NBFIX: native LJ already in the NonbondedForce
    system.addForce(fused)
    i_cmm = _index_of(system, 'CMMotionRemover')
    if i_cmm is not None:
        system.removeForce(i_cmm)


def check_lj(fileroot, cutoff_nm=0.9):
    """Validate: tabulated LJ vs analytic LJ total potential energy on the same
    coordinates (no minimization). Prints reference, analytic, and rel error."""
    import openmm.app as app
    from openmm import unit as u
    import nv_openmm_plugin as nv
    gro = app.GromacsGroFile('%s.gro' % fileroot)
    top = app.GromacsTopFile('%s.top' % fileroot,
                             periodicBoxVectors=gro.getPeriodicBoxVectors(), includeDir='.')
    kw = dict(nonbondedMethod=app.PME, nonbondedCutoff=cutoff_nm * u.nanometer,
              constraints=app.HBonds, rigidWater=True, hydrogenMass=1.5 * u.amu,
              ewaldErrorTolerance=5e-4, removeCMMotion=False)

    ref = top.createSystem(**kw)
    c = mm.Context(ref, mm.VerletIntegrator(1 * u.femtosecond),
                   mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'})
    c.setPositions(gro.positions)
    e_ref = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    del c

    sys2 = top.createSystem(**kw)
    convert_to_cupotential(sys2)
    c = mm.Context(sys2, mm.VerletIntegrator(1 * u.femtosecond),
                   mm.Platform.getPlatformByName('CUDA'), {'Precision': 'mixed'})
    c.setPositions(gro.positions)
    e_new = c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    rel = abs(e_new - e_ref) / max(1e-9, abs(e_ref))
    print('total PE  reference=%.3f  cuPotential=%.3f  rel=%.2e' % (e_ref, e_new, rel))
    return rel


if __name__ == '__main__':
    import sys
    check_lj(sys.argv[1] if len(sys.argv) > 1 else 'system')
