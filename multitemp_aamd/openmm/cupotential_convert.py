"""cuPotential conversion for the provided GROMACS force fields.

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
    parameterNames, particleParameters) for the equivalent analytic LJ. Every
    uniform (eps-scaled) hub-partner pair folds into a per-lambda uniform term;
    non-uniform overrides (ion pairs, r6 != r12) and non-hub pairs stay explicit."""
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

    # each uniform (C6 and C12 scale together) hub-partner pair folds into one
    # uniform term per distinct lambda; ion pairs (r6 != r12) and non-hub pairs
    # fall out to explicit A/B corrections. Energy is identical: for a uniform
    # pair (c12-lb12)/r^12-(c6-lb6)/r^6 == (lam-1)*LB.
    has_hub = (I == hub) | (J == hub)
    foldable = has_hub & np.isclose(r6, r12, rtol=1e-4)

    groups = []                           # [[lam, {partner types}, [lams]], ...]
    for k in np.where(foldable)[0]:
        partner = int(J[k] if I[k] == hub else I[k])
        L = float(r6[k])
        for grp in groups:
            if abs(grp[0] - L) < 1e-3:
                grp[1].add(partner); grp[2].append(L); break
        else:
            groups.append([L, {partner}, [L]])
    for grp in groups:
        grp[0] = float(np.mean(grp[2]))

    expl = ~foldable
    xt = sorted(set(I[expl]) | set(J[expl]))   # types needing explicit terms
    wt = (np.arange(n) == hub).astype(float)
    gmat = [np.isin(np.arange(n), list(parts)).astype(float) for _, parts, _ in groups]

    scale = '+'.join(f'{L - 1:.10g}*(g{gi}1*w2+g{gi}2*w1)' for gi, (L, _, _) in enumerate(groups))
    expr = f'4*e*((s/r)^12-(s/r)^6)*(1+{scale})' if groups else '4*e*((s/r)^12-(s/r)^6)'
    for i, j in zip(I[expl], J[expl]):
        a, b = xt.index(i), xt.index(j)
        expr += (f' + (x{a}1*x{b}2+x{b}1*x{a}2)*'
                 f'({c12[i, j] - lb12[i, j]:.10g}/r^12-({c6[i, j] - lb6[i, j]:.10g})/r^6)')
    expr += '; s=0.5*(sig1+sig2); e=sqrt(eps1*eps2)'

    ty = np.array([int(cnb.getParticleParameters(p)[0])
                   for p in range(cnb.getNumParticles())])
    cols = [sig[ty], eps[ty], wt[ty]] + [gg[ty] for gg in gmat] + [(ty == x).astype(float) for x in xt]
    rows = np.column_stack(cols).astype(float).tolist()
    names = ['sig', 'eps', 'w'] + [f'g{k}' for k in range(len(groups))] + [f'x{k}' for k in range(len(xt))]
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
