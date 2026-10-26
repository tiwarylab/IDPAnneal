"""Gaussian reference distributions for exponentially tilted TM (expTM).

The manuscript represents the joint diffused state as ``(x, eta)``, where
``x`` is the physical or learned feature state and
``eta = (alpha, beta^{-1})`` contains the thermodynamic controls. The thermal
coordinate ``beta^{-1}`` determines the variance of the harmonic reference
distribution, while exponential tilting shifts its mean by a control such as
pressure or chemical potential.

For compatibility with the existing API, this module calls the model variance
``temperatures`` and the final tilted-prior mean ``pressures``. Thus the
coordinate reference distribution implemented here is
``Normal(pressures, temperatures)``. In the manuscript's NPT convention,
``alpha = -P`` and the completed-square Gaussian has mean ``-alpha = P``.

All priors accept a shape with a leading batch placeholder. Internally,
``self.shape`` stores only ``(channels, spatial...)``. ``channels_info`` maps
the manuscript state to ``coordinate`` (feature state ``x``), ``fluctuation``
(``beta^{-1}``), and ``mean`` (the mean-shifting control) channels.
"""

import logging
import math

import torch

logger = logging.getLogger(__name__)


class UnitNormalPrior:
    """Independent unit Gaussian over a configured joint-state shape.

    This is the thermodynamically unstructured baseline. Unlike expTM's tilted
    harmonic prior, it does not encode ``beta^{-1}`` in the coordinate
    variance or a mean-shifting control in the coordinate mean.

    Args:
        shape: Full sample shape including a leading batch placeholder.
        channels_info: Mapping from channel roles to channel-index sequences.
    """

    def __init__(self, shape, channels_info):
        """Initialize the prior with the sample shape and channel definitions."""
        self.channels_info = channels_info
        self.num_mean_ch = len(self.channels_info["mean"])
        self.num_fluct_ch = len(self.channels_info["fluctuation"])
        self.num_coord_ch = len(self.channels_info["coordinate"])
        self.shape = list(shape)[1:]
        logger.debug(f"Initialized a Prior with shape {self.shape}.")
        logger.debug(f"The first dimension of the supplied {shape=} must be the batch size.")

    def sample(self, batch_size, *args, **kwargs):
        """Draw ``batch_size`` independent standard-normal samples."""
        shape = [batch_size] + self.shape
        return torch.normal(
            mean=0,
            std=1,
            size=shape,
            device=kwargs.get("device"),
        )


class GlobalEquilibriumHarmonicPrior(UnitNormalPrior):
    """Exponentially tilted harmonic reference distribution for expTM.

    For each coordinate component, the implemented distribution is

    ``p(x | alpha, beta) = Normal(mean=pressures, variance=temperatures)``.

    Here ``temperatures`` represents the model-space value proportional to
    ``beta^{-1}``, not necessarily a temperature measured directly in kelvin.
    ``pressures`` is the final Gaussian mean after completing the square. It
    may represent pressure in an NPT model or, with dataset-specific naming
    and sign conventions, another linear thermodynamic control such as
    chemical potential in a grand-canonical model.

    The explicit ``beta^{-1}`` and mean-control channels use unit Gaussian
    reference factors. The full joint reference distribution is assembled in
    coordinate, thermal-fluctuation, then mean-control order, so
    ``channels_info`` and ``shape`` must describe that layout consistently.
    """

    def __init__(self, shape, channels_info):
        """Initialize the tilted harmonic prior and joint-state channel map."""
        super().__init__(shape, channels_info)

    def sample(self, batch_size, pressures, temperatures, *args, **kwargs):
        """Draw samples from the thermodynamically parameterized reference.

        ``temperatures`` supplies the coordinate variance ``beta^{-1}``, and
        ``pressures`` supplies the completed-square coordinate mean. Both must
        broadcast to ``(batch_size, num_coordinate_channels, spatial...)``.
        """
        device = kwargs.get("device")
        if device is None:
            if isinstance(temperatures, torch.Tensor):
                device = temperatures.device
            elif isinstance(pressures, torch.Tensor):
                device = pressures.device

        dtype = torch.get_default_dtype()
        temperatures = torch.as_tensor(temperatures, dtype=dtype, device=device)
        pressures = torch.as_tensor(pressures, dtype=dtype, device=device)
        full_shape = [batch_size] + self.shape
        coord_shape = [batch_size, self.num_coord_ch] + self.shape[1:]
        fluct_shape = [batch_size, self.num_fluct_ch] + self.shape[1:]
        mean_shape = [batch_size, self.num_mean_ch] + self.shape[1:]
        samples = torch.empty(full_shape, dtype=dtype, device=device)

        coord_variances = temperatures.expand(*coord_shape)
        fluct_variances = torch.ones(
            fluct_shape,
            dtype=coord_variances.dtype,
            device=coord_variances.device,
        )
        variances = torch.cat(
            (coord_variances, fluct_variances, fluct_variances),
            dim=1,
        )

        coord_means = pressures.expand(*coord_shape)
        fluct_means = torch.zeros(
            mean_shape,
            dtype=coord_means.dtype,
            device=coord_means.device,
        )
        means = torch.cat((coord_means, fluct_means, fluct_means), dim=1)

        for sample_idx, (ch_variances, ch_means) in enumerate(zip(variances, means)):
            logger.debug(f"{ch_variances.shape}")
            samples[sample_idx] = torch.normal(
                mean=ch_means,
                std=torch.sqrt(ch_variances),
            )
        logger.debug(f"{samples.shape}")
        return samples

    def log_likelihood(self, samples, pressures, temperatures):
        """Evaluate the expTM joint reference log density.

        Coordinate channels follow the exponentially tilted harmonic factor
        with mean ``pressures`` and variance ``temperatures``. Explicit
        ``beta^{-1}`` and mean-control channels follow unit Gaussian factors.

        Args:
            samples: Samples shaped ``(B, C, spatial...)``.
            pressures: Scalar or broadcastable completed-square means. Under
                the manuscript's NPT convention this is ``P = -alpha``.
            temperatures: Scalar, per-batch, or per-coordinate-channel
                model variances representing ``beta^{-1}``.

        Returns:
            Tensor of shape ``(B,)`` containing the log density summed over
            every non-batch dimension.
        """
        samples = torch.as_tensor(samples)
        dtype, device = samples.dtype, samples.device
        batch_size = samples.shape[0]

        total_channels = self.shape[0]
        expected_channels = (
            self.num_coord_ch + self.num_fluct_ch + self.num_mean_ch
        )
        if total_channels != expected_channels:
            raise ValueError(
                "Channel mismatch: "
                f"total={total_channels}, coordinate={self.num_coord_ch}, "
                f"fluctuation={self.num_fluct_ch}, mean={self.num_mean_ch}"
            )

        spatial_shape = list(self.shape[1:])
        coord_shape = [batch_size, self.num_coord_ch] + spatial_shape
        fluct_shape = [batch_size, self.num_fluct_ch] + spatial_shape
        mean_shape = [batch_size, self.num_mean_ch] + spatial_shape

        temperature_tensor = torch.as_tensor(
            temperatures,
            dtype=dtype,
            device=device,
        )

        def to_coord_variances(tensor):
            """Expand supported ``beta^{-1}`` shapes to ``coord_shape``.

            Accepted minimal forms:
            scalar, ``[B]``, ``[B, 1]``, ``[1, C]``, or ``[B, C]``.
            """
            if tensor.ndim == 0:
                tensor = tensor.expand(batch_size).view(
                    batch_size,
                    *([1] * (len(coord_shape) - 1)),
                )
            elif tensor.ndim == 1:
                if tensor.numel() == 1:
                    tensor = tensor.expand(batch_size).view(
                        batch_size,
                        *([1] * (len(coord_shape) - 1)),
                    )
                elif tensor.numel() == batch_size:
                    tensor = tensor.view(
                        batch_size,
                        *([1] * (len(coord_shape) - 1)),
                    )
                else:
                    raise ValueError(
                        f"temperatures shape {list(tensor.shape)} is incompatible "
                        f"with batch size {batch_size}"
                    )
            elif tensor.ndim == 2:
                tensor_batch, tensor_channels = tensor.shape
                trailing_dims = [1] * (len(coord_shape) - 2)
                if (
                    tensor_batch == batch_size
                    and tensor_channels == self.num_coord_ch
                ):
                    tensor = tensor.view(
                        batch_size,
                        self.num_coord_ch,
                        *trailing_dims,
                    )
                elif tensor_batch == batch_size and tensor_channels == 1:
                    tensor = tensor.view(batch_size, 1, *trailing_dims)
                elif tensor_batch == 1 and tensor_channels == self.num_coord_ch:
                    tensor = tensor.expand(
                        batch_size,
                        self.num_coord_ch,
                    ).view(batch_size, self.num_coord_ch, *trailing_dims)
                elif tensor_batch == 1 and tensor_channels == 1:
                    tensor = tensor.expand(batch_size, 1).view(
                        batch_size,
                        1,
                        *trailing_dims,
                    )

            try:
                return tensor.expand(*coord_shape)
            except RuntimeError as error:
                raise ValueError(
                    "temperatures with shape "
                    f"{list(temperature_tensor.shape)} cannot broadcast to "
                    f"{coord_shape}"
                ) from error

        coord_variances = to_coord_variances(temperature_tensor)
        fluct_variances = torch.ones(fluct_shape, dtype=dtype, device=device)
        variances = torch.cat(
            (coord_variances, fluct_variances, fluct_variances),
            dim=1,
        )

        pressure_tensor = torch.as_tensor(
            pressures,
            dtype=dtype,
            device=device,
        )
        coord_means = pressure_tensor.expand(*coord_shape)
        fluct_means = torch.zeros(mean_shape, dtype=dtype, device=device)
        means = torch.cat((coord_means, fluct_means, fluct_means), dim=1)

        variances = torch.clamp(variances, min=1e-12)

        if variances.shape != samples.shape:
            raise ValueError(
                f"Shape mismatch: variances {list(variances.shape)} "
                f"vs samples {list(samples.shape)}"
            )

        log_probs = -0.5 * (
            (samples - means).pow(2) / variances
            + torch.log(2 * math.pi * variances)
        )
        return log_probs.sum(dim=tuple(range(1, log_probs.ndim)))
