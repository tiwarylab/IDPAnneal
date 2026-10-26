"""Core components for Exponentially Tilted Thermodynamic Maps.

Modules
-------
backbone
    Device-aware wrappers around PyTorch prediction networks.
diffusion_process
    VP transport between ensemble data and the tilted reference.
diffusion_model
    Joint-state training, sampling, and likelihood orchestration.
prior
    Harmonic Gaussian references parameterized by ``alpha`` and ``beta^{-1}``.
loader
    Joint-state transforms, dequantization, and trajectory loading.
utils
    Shape and interpolation helpers shared by the core modules.
"""
