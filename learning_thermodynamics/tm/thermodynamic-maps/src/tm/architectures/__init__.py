"""Neural network architectures used as diffusion prediction models.

The package includes 1D convolutional and MLP models for tensors shaped
``(batch, channels, length)``, plus several 2D U-Net variants for tensors
shaped ``(batch, channels, height, width)``.

Architecture modules are not imported eagerly because some legacy 2D modules
have optional dependencies that are not part of the minimal environment.
"""
