"""One-dimensional residual U-Net-style diffusion architecture.

Despite the U-Net name, this variant does not change spatial resolution and
does not apply attention. It uses skip connections between repeated residual
blocks while preserving ``(batch, channels, length)`` throughout the network.
"""

import math
from functools import partial

import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, reduce

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d

class WeightStandardizedConv2d(nn.Conv1d):
    """One-dimensional convolution with per-output-channel standardized weights.

    The historical class name contains ``Conv2d`` but the implementation
    subclasses and applies :class:`torch.nn.Conv1d`.
    """
    def forward(self, x):
        # Set epsilon based on dtype.
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3


        weight = self.weight

        # Compute mean over non-output channel dimensions using einops.
        mean = reduce(weight, "o ... -> o 1 1", "mean")
        var_manual = torch.var(
            weight,
            dim=list(range(1, weight.ndim)),
            unbiased=False,
        ).view(weight.shape[0], 1, 1)

        # Normalize the weights.
        normalized_weight = (weight - mean) * (var_manual + eps).rsqrt()

        # Apply the convolution with standardized weights.
        return F.conv1d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


# sinusoidal positional embeddings

class SinusoidalPosEmb(nn.Module):
    """Encode scalar diffusion times using fixed sinusoidal features."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class RandomOrLearnedSinusoidalPosEmb(nn.Module):
    """Encode scalar times with random or trainable Fourier frequencies."""
    def __init__(self, dim, is_random=False):
        super().__init__()
        assert (dim % 2) == 0
        half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(half_dim), requires_grad=not is_random)

    def forward(self, x):
        x = rearrange(x, "b -> b 1")
        freqs = x * rearrange(self.weights, "d -> 1 d") * 2 * math.pi
        fouriered = torch.cat((freqs.sin(), freqs.cos()), dim=-1)
        fouriered = torch.cat((x, fouriered), dim=-1)
        return fouriered

# building block modules

class Block(nn.Module):
    """Weight-standardized convolution, group normalization, and SiLU activation."""
    def __init__(self, dim, dim_out, groups=8):
        super().__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x

class ResnetBlock(nn.Module):
    """Two convolutional blocks with a residual path and optional time FiLM."""
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8):
        super().__init__()
        self.mlp = (
            nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
            if exists(time_emb_dim)
            else None
        )

        self.block1 = Block(dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp) and exists(time_emb):
            time_emb = self.mlp(time_emb)
            time_emb = rearrange(time_emb, "b c -> b c 1")
            scale_shift = time_emb.chunk(2, dim=1)
    
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h, scale_shift=scale_shift)
        return h + self.res_conv(x)


# The updated Unet1D class without attention and up/down sampling.
class Unet1D(nn.Module):
    """Residual sequence model for one-dimensional diffusion tensors.

    Args:
        dim: Base feature width and fixed time-embedding width.
        init_dim: Internal channel width. Defaults to ``dim``.
        out_dim: Number of output channels. Defaults to ``channels`` or twice
            that value when ``learned_variance`` is enabled.
        num_resolutions: Number of repeated down/up block groups. Resolution is
            not actually changed in this implementation.
        channels: Number of input channels.
        self_condition: Whether to concatenate a previous prediction to input.
        resnet_block_groups: Group count used by :class:`torch.nn.GroupNorm`.
        learned_variance: Whether the default output has twice as many channels.
        learned_sinusoidal_cond: Select learned Fourier time features.
        random_fourier_features: Use fixed random Fourier frequencies.
        learned_sinusoidal_dim: Fourier-feature width.
        **kwargs: Ignored compatibility options.
    """
    def __init__(
        self,
        dim,
        init_dim=None,
        out_dim=None,
        num_resolutions=4,  # number of levels
        channels=3,
        self_condition=False,
        resnet_block_groups=8,
        learned_variance=False,
        learned_sinusoidal_cond=False,
        random_fourier_features=False,
        learned_sinusoidal_dim=16,
        **kwargs
    ):
        super().__init__()

        self.channels = channels
        self.self_condition = self_condition
        input_channels = channels * (2 if self_condition else 1)

        # All blocks will now keep the same number of channels.
        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv1d(input_channels, init_dim, 7, padding=3)

        # time embedding
        time_dim = dim * 4

        self.random_or_learned_sinusoidal_cond = (
            learned_sinusoidal_cond or random_fourier_features
        )
        if self.random_or_learned_sinusoidal_cond:
            sinu_pos_emb = RandomOrLearnedSinusoidalPosEmb(
                learned_sinusoidal_dim, random_fourier_features
            )
            fourier_dim = learned_sinusoidal_dim + 1
        else:
            sinu_pos_emb = SinusoidalPosEmb(dim)
            fourier_dim = dim

        self.time_mlp = nn.Sequential(
            sinu_pos_emb,
            nn.Linear(fourier_dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        block_klass = partial(ResnetBlock, groups=resnet_block_groups)

        # Build down-sampling blocks (without downsampling or attention)
        self.downs = nn.ModuleList([])
        for _ in range(num_resolutions):
            self.downs.append(nn.ModuleList([
                block_klass(init_dim, init_dim, time_emb_dim=time_dim),
                block_klass(init_dim, init_dim, time_emb_dim=time_dim),
            ]))

        # Middle blocks, with mid attention removed.
        self.mid_block1 = block_klass(init_dim, init_dim, time_emb_dim=time_dim)
        self.mid_attn = nn.Identity()  # attention removed
        self.mid_block2 = block_klass(init_dim, init_dim, time_emb_dim=time_dim)

        # Build up-sampling blocks (without upsampling or attention)
        self.ups = nn.ModuleList([])
        for _ in range(num_resolutions):
            # Each up level gets a concatenated input of (x, skip) so input channels = init_dim * 2.
            self.ups.append(nn.ModuleList([
                block_klass(init_dim * 2, init_dim, time_emb_dim=time_dim),
                block_klass(init_dim * 2, init_dim, time_emb_dim=time_dim),
            ]))

        default_out_dim = channels * (1 if not learned_variance else 2)
        self.out_dim = default(out_dim, default_out_dim)

        # Final layers combine the result with the initial conv features.
        self.final_res_block = block_klass(init_dim * 2, init_dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv1d(init_dim, self.out_dim, 1)

    def forward(self, x, time, x_self_cond=None):
        """Return a prediction with the same length axis as ``x``.

        Args:
            x: Tensor shaped ``(N, C, L)``.
            time: Diffusion values shaped ``(N,)``.
            x_self_cond: Optional tensor matching ``x``.
        """
        if self.self_condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)
        h = []

        # Down path: apply two Resnet blocks per level and store outputs for skip connections.
        for block1, block2 in self.downs:
            x = block1(x, t)
            h.append(x)
            x = block2(x, t)
            h.append(x)
            # Downsampling removed: x remains unchanged

        # Middle part.
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)  # Identity here.
        x = self.mid_block2(x, t)

        # Up path: for each level, concatenate skip connections and apply blocks.
        for block1, block2 in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)
            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            # Upsampling removed: x remains unchanged

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t)
        return self.final_conv(x)
