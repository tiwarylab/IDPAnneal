"""Small utilities shared by expTM core modules."""

import torch.nn.functional as F


def exists(x):
    """
    Check if a variable exists (is not None).

    Args:
        x: Any variable.

    Returns:
        bool: True if the variable is not None, False otherwise.
    """
    return x is not None


def default(val, d):
    """Return ``val`` when it is not ``None``.

    The current implementation returns ``None`` when ``val`` is ``None``;
    ``d`` is retained in the signature but is not used. This differs from the
    similarly named helpers in the architecture modules.
    """
    if exists(val):
        return val
    # Uncomment the following line if d is a function (is_lambda(d))
    # return d() if is_lambda(d) else d


def next_divisible_by_groups(n, groups):
    """Return the smallest integer greater than or equal to ``n`` divisible by ``groups``."""
    remainder = n % groups
    if remainder == 0:
        return n  # The number is already divisible by 'groups'
    else:
        return n + (groups - remainder)


class Interpolater:
    """Resize spatial dimensions before and after a model forward pass.

    The class name is retained for API compatibility. Both methods use
    PyTorch's ``nearest-exact`` interpolation and therefore expect tensors in
    ``(batch, channels, spatial...)`` layout.
    """

    def __init__(self, data_shape: tuple, target_shape: tuple):
        """
        Initialize the Interpolater with data and target shapes.

        Args:
            data_shape (tuple): Shape of the original data.
            target_shape (tuple): Target shape for interpolation.
        """
        self.data_shape, self.target_shape = data_shape, target_shape

    def to_target(self, x):
        """
        Interpolate data to the target shape.

        Args:
            x (torch.Tensor): Input data.

        Returns:
            torch.Tensor: Interpolated data.
        """
        return F.interpolate(x, size=self.target_shape, mode="nearest-exact")

    def from_target(self, x):
        """
        Interpolate data from the target shape to the original shape.

        Args:
            x (torch.Tensor): Input data.

        Returns:
            torch.Tensor: Interpolated data.
        """
        return F.interpolate(x, size=self.data_shape, mode="nearest-exact")
