"""Discrete variance-preserving transport kernels for expTM.

The manuscript defines forward and reverse processes in the joint state
``(x, eta)``, where ``eta = (alpha, beta^{-1})`` contains the thermodynamic
controls. This implementation stores that state in feature, thermal-control,
and mean-control channels and applies the same discrete VP transport to all
channels.

Schedule ``alpha_t`` and ``beta_t`` values in this module are diffusion
coefficients. They are distinct from the manuscript's thermodynamic tilt
``alpha`` and inverse temperature ``beta``.
"""

import math
import torch
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)



def polynomial_noise(t, alpha_max, alpha_min, s=1e-5, **kwargs):
    """Build a polynomial variance schedule.

    Args:
        t: Monotonic time grid of length ``T + 1``.
        alpha_max: Accepted for schedule-registry compatibility; unused.
        alpha_min: Accepted for schedule-registry compatibility; unused.
        s: Endpoint smoothing factor.
        **kwargs: Additional unused schedule parameters.

    Returns:
        Tuple ``(betas, alphas_cumprod)``, each with length ``T``.
    """
    T = t[-1]
    alphas = (1 - 2 * s) * (1 - (t / T) ** 2) + s
    a = alphas[1:] / alphas[:-1]
    a[a**2 < 0.001] = 0.001
    alpha_schedule = torch.cumprod(a, 0)
    betas = 1 - a
    return betas, alpha_schedule


def cosine_noise_schedule(t: torch.Tensor, s: float = 0.001, **kwargs):
    """Build a cosine schedule on the supplied time grid.

    Args:
        t: Integer-like time grid whose final value is the number of steps.
        s: Small offset that prevents a singular schedule endpoint.
        **kwargs: Additional unused schedule parameters.

    Returns:
        Tuple ``(betas, alphas_cumprod)`` with shape ``(T,)`` for each tensor,
        where ``T = len(t) - 1``.
    """
    T = t[-1].item()  # e.g. T
    steps = torch.arange(T + 1, device=t.device, dtype=t.dtype)  # 0..T

    raw = torch.cos(((steps / T) + s) / (1 + s) * (math.pi / 2)) ** 2
    raw = raw / raw[0]
    raw = torch.clamp(raw, 0.0, 0.999)

    # bar_alpha_0..bar_alpha_{T-1}: length T
    alphas_cumprod = raw[:-1]                           # (T,)

    # per-step ratio a_t = bar_alpha_{t+1} / bar_alpha_t
    a = raw[1:] / raw[:-1]                              # (T,)
    betas = torch.clamp(1.0 - a, 0.0, 0.999)            # (T,)

    return betas, alphas_cumprod


NOISE_FUNCS = {
    "polynomial": polynomial_noise,
    "cosine": cosine_noise_schedule,
}


class DiffusionProcess:
    """Store the VP schedule used to transport the joint expTM state."""

    def __init__(
        self,
        num_diffusion_timesteps,
        noise_schedule,
        alpha_max,
        alpha_min,
        beta_start,
        beta_end,
        NOISE_FUNCS,
    ):
        """
        Initialize a DiffusionProcess.

        Args:
            num_diffusion_timesteps (int): Number of diffusion timesteps.
            noise_schedule (str): Noise schedule type.
            alpha_max (float): Maximum alpha value.
            alpha_min (float): Minimum alpha value.
            beta_start (float): Optional schedule parameter passed to the
                selected function.
            beta_end (float): Optional schedule parameter passed to the
                selected function.
            NOISE_FUNCS (dict): Mapping from schedule names to callables that
                return ``(betas, alphas_cumprod)``.
        """
        self.num_diffusion_timesteps = num_diffusion_timesteps
        self.times = torch.arange(num_diffusion_timesteps)  # 0..T-1

        betas, alphas_cumprod = NOISE_FUNCS[noise_schedule](
            t=torch.arange(num_diffusion_timesteps + 1),
            alpha_max=alpha_max,
            alpha_min=alpha_min,
            beta_start=beta_start,
            beta_end=beta_end,
        )

        # shapes: (T,)
        self.betas = betas
        self.alphas = 1.0 - self.betas          # per-step α_t
        self.alphas_cumprod = alphas_cumprod    # bar_alpha_t, length T


class VPDiffusion(DiffusionProcess):
    """Discrete VP approximation to the expTM forward and reverse processes.

    Thermodynamic structure enters through the joint-state channels and the
    tilted reference distribution supplied by ``prior``.
    """

    def __init__(
        self,
        num_diffusion_timesteps,
        noise_schedule="cosine",
        alpha_max=20.0,
        alpha_min=0.01,
        beta_start=0.001,
        beta_end=0.02,
        NOISE_FUNCS=NOISE_FUNCS,
    ):
        """
        Initialize a VPDiffusion process.

        Args:
            num_diffusion_timesteps (int): Number of diffusion timesteps.
            noise_schedule (str): Noise schedule type.
            alpha_max (float): Maximum alpha value.
            alpha_min (float): Minimum alpha value.
            beta_start (float): Optional schedule parameter.
            beta_end (float): Optional schedule parameter.
            NOISE_FUNCS (dict): Noise-schedule registry.
        """
        super().__init__(
            num_diffusion_timesteps,
            noise_schedule,
            alpha_max,
            alpha_min,
            beta_start,
            beta_end,
            NOISE_FUNCS
        )
        # self.bmul = vmap(torch.mul)
        
    @staticmethod
    def _scale_like(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """Multiply a joint-state tensor by a broadcast schedule coefficient.

        ``s`` has shape ``()`` or ``(B,)`` and is broadcast across channel and
        spatial dimensions.
        """
        if s.ndim == 0:
            return x * s
        while s.ndim < x.ndim:
            s = s.view(-1, *([1] * (x.ndim - 1)))
        return x * s

    def kernel(self, mode, *args, **kwargs):
        """Dispatch a forward, reverse, or closed-form training kernel.

        Forward transport maps ensemble data toward the tilted thermodynamic
        reference. Reverse transport maps reference samples toward the learned
        ensemble. Jump kernels implement the closed-form VP marginals used in
        training.
    
        Args:
            mode (str): One of ``"forward"``, ``"jump"``, ``"reverse"``, or
                ``"reverse_jump"``.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.
    
        Returns:
            Depends on the mode:
                - 'forward': (x_t_next, noise, score)
                - 'jump': (x_{jump_t}, noise, score)
                - ``reverse``: ``(x_{t-1}, predicted_noise, None)``
                - ``reverse_jump``: ``(predicted_x0, predicted_noise, None)``
        """
        if mode == "jump":
            return self._forward_kernel_jump(*args, **kwargs)
        elif mode == "forward":
            if kwargs.get('likelihood', True):
                return self._forward_kernel_network_noise(*args, **kwargs)
            else:
                return self._forward_kernel_prior_noise(*args, **kwargs)
        elif mode == "reverse":
            return self._reverse_kernel(*args, **kwargs)
        elif mode == "reverse_jump":
            return self._reverse_kernel_jump(*args, **kwargs)
        else:
            raise ValueError("Mode must be 'forward', 'jump', or 'reverse'")

    def _forward_kernel_jump(self, x, t, prior, **prior_kwargs):
        """Draw a closed-form forward marginal of the joint expTM state.
    
        ``x_t = sqrt(bar_alpha_t) x_0 + sqrt(1 - bar_alpha_t) eps``,
        where ``eps`` is drawn from the thermodynamically parameterized
        reference rather than an unconditional unit Gaussian.
        """
        bar_alpha_t = self.alphas_cumprod[t]
        noise = prior.sample(**prior_kwargs)
    
        x_jump = self._scale_like(x, bar_alpha_t.sqrt()) + \
                 self._scale_like(noise, (1.0 - bar_alpha_t).sqrt())
    
        return x_jump, noise, None

    def _forward_kernel_prior_noise(self, x_t, t, prior, **prior_kwargs):
        """Advance one Markov step toward the tilted reference.
    
        ``x_{t+1} = sqrt(alpha_t) x_t + sqrt(1 - alpha_t) eps``.
        """
        alpha_t = self.alphas[t]
        noise = prior.sample(**prior_kwargs)
    
        x_t_next = self._scale_like(x_t, alpha_t.sqrt()) + \
                   self._scale_like(noise, (1.0 - alpha_t).sqrt())
    
        return x_t_next, noise, None
    
    def _forward_kernel_network_noise(self, x_t, t, prior, backbone, network_pred_type,
                                      t_next=None, **kwargs):
        """Advance forward using the network's joint-state prediction.

        This differentiable update follows the cumulative VP schedule used for
        training and supports divergence-based likelihood tracking.
    
        If network_pred_type == "noise":
            eps_pred = backbone(x_t, alpha_bar_t)
            x0_t = (x_t - sqrt(1 - alpha_bar_t) * eps_pred) / sqrt(alpha_bar_t)
            x_{t_next} = sqrt(alpha_bar_{t_next}) * x0_t + sqrt(1 - alpha_bar_{t_next}) * eps_pred
    
        If network_pred_type == "x0":
            x0_t = backbone(x_t, alpha_bar_t)
            eps_pred = (x_t - sqrt(alpha_bar_t) * x0_t) / sqrt(1 - alpha_bar_t)
        """
        if t_next is None:
            # assume t_next = t+1 if not provided
            t_next = t + 1
    
        bar_alpha_t = self.alphas_cumprod[t]        # (B,)
        bar_alpha_next = self.alphas_cumprod[t_next]
    
        if network_pred_type == "noise":
            eps_pred = backbone(x_t, bar_alpha_t)
            noise_rescaled = self._scale_like(eps_pred, (1.0 - bar_alpha_t).sqrt())
            x0_t = self._scale_like(x_t - noise_rescaled, 1.0 / bar_alpha_t.sqrt())
    
        elif network_pred_type == "x0":
            x0_t = backbone(x_t, bar_alpha_t)
            eps_pred = (x_t - self._scale_like(x0_t, bar_alpha_t.sqrt())) / \
                       (1.0 - bar_alpha_t).sqrt()
    
        else:
            raise ValueError("network_pred_type must be 'noise' or 'x0'")
    
        x_t_next = self._scale_like(x0_t, bar_alpha_next.sqrt()) + \
                   self._scale_like(eps_pred, (1.0 - bar_alpha_next).sqrt())
    
        return x_t_next, eps_pred, None


    def _reverse_kernel(self, x_t, t, backbone, network_pred_type, **kwargs):
        """Step from the tilted reference toward the learned ensemble.

        The backbone predicts the noise or clean value of the complete joint
        tensor ``(x, alpha, beta^{-1})``. It therefore learns coupled
        corrections to feature and thermodynamic-control channels.
    
        ``x_prev = sqrt(bar_alpha_{t-1}) x0_t
        + sqrt(1 - bar_alpha_{t-1}) eps_pred``.
    
        ``x0_t`` and ``eps_pred`` are reconstructed using the same
        ``bar_alpha_t`` that defines the training marginal.
        """
        bar_alpha_t = self.alphas_cumprod[t]
    
        t_prev = t - 1
        t_prev = torch.clamp(t_prev, min=0)
        bar_alpha_prev = self.alphas_cumprod[t_prev]
    
        if network_pred_type == "noise":
            eps_pred = backbone(x_t, bar_alpha_t)
            noise_rescaled = self._scale_like(eps_pred, (1.0 - bar_alpha_t).sqrt())
            x0_t = self._scale_like(x_t - noise_rescaled, 1.0 / bar_alpha_t.sqrt())
    
        elif network_pred_type == "x0":
            x0_t = backbone(x_t, bar_alpha_t)
            eps_pred = (x_t - self._scale_like(x0_t, bar_alpha_t.sqrt())) / \
                       (1.0 - bar_alpha_t).sqrt()
        else:
            raise ValueError("Please provide a valid prediction type: 'noise' or 'x0'")
    
        x_t_prev = self._scale_like(x0_t, bar_alpha_prev.sqrt()) + \
                   self._scale_like(eps_pred, (1.0 - bar_alpha_prev).sqrt())
    
        return x_t_prev, eps_pred, None


    def _reverse_kernel_jump(self, x_t, t, backbone, network_pred_type, **kwargs):
        """Reconstruct the clean joint state from a noised training sample.
    
        ``x0_t = (x_t - sqrt(1 - bar_alpha_t) eps_pred)
        / sqrt(bar_alpha_t)``.
        """
        bar_alpha_t = self.alphas_cumprod[t]
    
        if network_pred_type == "noise":
            eps_pred = backbone(x_t, bar_alpha_t)
            noise_rescaled = self._scale_like(eps_pred, (1.0 - bar_alpha_t).sqrt())
            x0_t = self._scale_like(x_t - noise_rescaled, 1.0 / bar_alpha_t.sqrt())
        elif network_pred_type == "x0":
            x0_t = backbone(x_t, bar_alpha_t)
            eps_pred = (x_t - self._scale_like(x0_t, bar_alpha_t.sqrt())) / \
                       (1.0 - bar_alpha_t).sqrt()
        else:
            raise ValueError("Please provide a valid prediction type: 'noise' or 'x0'")
    
        return x0_t, eps_pred, None


    def step(self, mode, x, t, t_next, backbone=None, network_pred_type=None, 
             prior=None, likelihood=False, control_dict=None, gamma=None, **kwargs):
        """Advance one adjacent step of the joint expTM transport.
    
        Args:
            mode (str): Operation mode: 'forward' or 'reverse'.
            x (torch.Tensor): Current joint feature/control state.
            t (torch.Tensor): Current indices with shape ``(B,)``.
            t_next (torch.Tensor): Adjacent indices with shape ``(B,)``.
            backbone: Backbone model (used in reverse mode to predict noise or x0).
            network_pred_type (str): Either ``"noise"`` or ``"x0"`` when a
                prediction backbone is used.
            prior: Tilted thermodynamic reference used in forward mode.
            likelihood (bool): If True, uses the network-based forward kernel.
            control_dict (dict): Optional requested values for explicit
                thermodynamic-control channels.
            gamma (float): Strength of the channel-control update.
            **kwargs: Additional keyword arguments.
    
        Returns:
            torch.Tensor: Updated joint state.
        """
        if mode == "forward":
            x_next, noise, _ = self.kernel(
                mode="forward",
                x_t=x,
                t=t,
                t_next=t_next,
                prior=prior,
                likelihood=likelihood,
                backbone=backbone,
                network_pred_type=network_pred_type,
                **kwargs
            )
    
        elif mode == "reverse":
            x_next, noise, _ = self.kernel(
                mode="reverse",
                x_t=x,
                t=t,
                backbone=backbone,
                network_pred_type=network_pred_type,
                **kwargs
            )
    
        else:
            raise ValueError("Mode must be 'forward' or 'reverse'")
        # Keep eta=(alpha, beta^{-1}) channels near the requested bath
        # condition while the learned map updates the full joint state.
        if control_dict:
            for channel, channel_control in control_dict.items():
                target = x_next[:, channel]
                control = torch.as_tensor(
                    channel_control,
                    dtype=target.dtype,
                    device=target.device,
                )
                while control.ndim > target.ndim and control.shape[-1] == 1:
                    control = control.squeeze(-1)
                while control.ndim < target.ndim:
                    control = control.unsqueeze(-1)
                alpha_factor = gamma * self._scale_like(
                    torch.ones_like(target),
                    self.alphas[t_next],
                )
                x_next[:, channel] = (
                    (1 - alpha_factor).sqrt() * target
                    + alpha_factor.sqrt() * control
                )
    
        return x_next
