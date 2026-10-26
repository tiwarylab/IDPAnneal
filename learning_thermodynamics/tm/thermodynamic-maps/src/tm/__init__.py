"""Exponentially Tilted Thermodynamic Maps (expTM).

The package provides discrete diffusion transport, exponentially tilted
Gaussian references, joint-state datasets, and prediction networks for
learning maps across temperature and a mean-shifting thermodynamic control
such as pressure or chemical potential.

Most user-facing components live in :mod:`tm.core` and
:mod:`tm.architectures`. The package intentionally does not import those
components here so importing :mod:`tm` remains lightweight.
"""
