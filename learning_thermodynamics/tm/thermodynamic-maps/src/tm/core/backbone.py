
"""Device-aware wrappers for networks acting on the expTM joint state.

Backbones own the prediction model, optimizer, scheduler, checkpoint state,
and optional spatial interpolation. The network input contains both feature
coordinates and explicit thermodynamic-control channels, so one prediction
models the coupled score or denoising field in ``(x, alpha, beta^{-1})``.
"""

import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import MultiStepLR
from tm.core.utils import Interpolater, default

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class Backbone(nn.Module):
    """Base wrapper for a PyTorch joint-state prediction model.

    Args:
        model: Prediction network managed by the wrapper.
        data_shape: Input size for each spatial dimension.
        target_shape: Model-facing size for each spatial dimension.
        num_dims: Total tensor rank, including batch and channel dimensions.
        lr: Learning rate for optimization.
        optim: Reserved optimizer override. The current implementation always
            selects its internally constructed Adam optimizer.
        scheduler: Reserved scheduler override. The current implementation
            always selects its internal
            :class:`torch.optim.lr_scheduler.MultiStepLR`.
        interpolate: Whether subclasses should resize data around model calls.

    Note:
        ``data_shape`` and ``target_shape`` are scalar sizes repeated across
        the ``num_dims - 2`` spatial dimensions.
    """

    def __init__(
        self,
        model,
        data_shape,
        target_shape,
        num_dims=3,
        lr=1e-3,
        optim=None,
        scheduler=None,
        interpolate=True,
    ):
        super().__init__()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print("Using device ", self.device, "for expTM", flush=True)

        self.model = model
        if torch.cuda.is_available():
            device = torch.device("cuda")
            self.model.to(device)
        else:
            device = torch.device("cpu")
            self.model.to(device)

        data_shape = tuple(
            [data_shape] * (num_dims - 2)
        )  # Ignore batch and channel dims
        target_shape = tuple([target_shape] * (num_dims - 2))

        self.interpolate = interpolate
        if self.interpolate:
            self.interp = Interpolater(data_shape, target_shape)
        dim_vec = torch.ones(num_dims)
        dim_vec[0] = -1
        self.expand_batch_to_dims = tuple(dim_vec)
        self.state = None
        self.start_epoch = 0

        optim_dict = {
            "Adam": torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=False,
                betas=(0.9, 0.999),
                amsgrad=True,
                eps=1e-9,
            )
        }

        self.optim = default(optim_dict["Adam"], optim)

        scheduler_dict = {
            "multistep": MultiStepLR(self.optim, milestones=[300], gamma=0.1),
        }

        self.scheduler = default(scheduler_dict["multistep"], scheduler)

    @staticmethod
    def get_model_path(model_dir, epoch, identifier='model'):
        """Return the checkpoint path for an identifier and epoch label."""
        return os.path.join(model_dir, f"{identifier}_{epoch}.pt")

    def save_state(self, model_dir, epoch, identifier='model'):
        """
        Save internal state of the backbone model.

        Args:
            model_dir: Directory in which to create the checkpoint.
            epoch: Epoch number or label embedded in the filename.
            identifier: Filename prefix used to distinguish models.
        """
        states = {
            "model": self.model.state_dict(),
            "optim": self.optim.state_dict(),
            "epoch": epoch,
        }
        os.makedirs(model_dir, exist_ok=True)
        save_path = self.get_model_path(model_dir, epoch, identifier=identifier)
        torch.save(states, save_path)

    def load_state(self, model_dir, epoch, identifier='model', device=0):
        """
        Load internal state of the backbone model.

        Args:
            model_dir: Directory containing the checkpoint.
            epoch: Epoch number or label embedded in the filename.
            identifier: Filename prefix used to distinguish models.
            device: ``0`` selects the backbone device; otherwise a valid
                :class:`torch.device` constructor argument.

        Returns:
            dict: Checkpoint containing ``model``, ``optim``, and ``epoch``.
        """
        if device==0: device=self.device
        print("load_state using device choice:",device,flush=True)
        state_dict = torch.load(
            self.get_model_path(model_dir, epoch, identifier=identifier),
            map_location=torch.device(device),
        )
        return state_dict

    def load_model(self, model_dir, epoch, identifier='model', device=0):
        """
        Load model, optimizer, and starting epoch from state dict.

        Args:
            model_dir: Directory containing the checkpoint.
            epoch: Epoch number or label embedded in the filename.
            identifier: Filename prefix used to distinguish models.
            device: Device mapping forwarded to :meth:`load_state`.
        """
        state_dict = self.load_state(model_dir, epoch, identifier=identifier, device=device)
        self.model.load_state_dict(state_dict["model"])
        self.optim.load_state_dict(state_dict["optim"])
        try:
            epoch = int(state_dict["epoch"])
        except:
            epoch = 0
        self.start_epoch = epoch + 1


class ConvBackbone(Backbone):
    """Wrap a convolutional expTM predictor with optional self-conditioning.

    Args:
        model: The deep learning model to wrap.
        data_shape: The shape of the input data.
        target_shape: The shape of the target data.
        num_dims: Total tensor rank, including batch and channel dimensions.
        lr: Learning rate for optimization.
        optim: Optimization method (default is Adam).
        eval_mode: ``"train"`` enables stochastic self-conditioning;
            ``"sample"`` always self-conditions when enabled.
        self_condition: Whether to request a preliminary model prediction.
        scheduler: Learning rate scheduler (default is MultiStepLR).
        interpolate: Whether to resize input data to ``target_shape`` and the
            output back to ``data_shape``.

    Note:
        The current constructor does not forward ``interpolate`` to
        :class:`Backbone`, so interpolation remains enabled regardless of the
        supplied value.
    """

    def __init__(
        self,
        model,
        data_shape,
        target_shape,
        num_dims=4,
        lr=1e-3,
        optim=None,
        eval_mode="train",
        self_condition=False,
        scheduler=None,
        interpolate=True
    ):
        super().__init__(
            model, data_shape, target_shape, num_dims, lr, optim, scheduler
        )

        self.eval_mode = eval_mode
        self.self_condition = self_condition

    def get_self_condition(self, data, t):
        """Return a detached preliminary joint-state prediction when enabled."""
        if self.eval_mode == "train" and self.self_condition == True:
            if torch.rand(1) < 0.5:
                with torch.no_grad():
                    return self.model(data.to(self.device), t.to(self.device))
            else:
                return None
        elif self.eval_mode == "sample" and self.self_condition == True:
            return self.model(data.to(self.device), t.to(self.device))
        else:
            return None

    def forward(self, batch, t):
        """Predict noise or clean values for the full joint-state tensor."""
        if self.interpolate:
            upsampled = self.interp.to_target(batch)
        else:
            upsampled = batch

        self_condition = self.get_self_condition(upsampled, t)
        upsampled_out = self.model(
            x=upsampled.to(self.device), time=t.to(self.device), x_self_cond=self_condition
        )
        if self.interpolate:
            batch_out = self.interp.from_target(upsampled_out.to("cpu"))
        else:
            batch_out = upsampled_out.to("cpu")

        return batch_out


class GraphBackbone(Backbone):
    """Placeholder for a future graph-network backbone.

    ``forward`` is intentionally unimplemented and currently returns ``None``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        pass

    def forward(self, batch, t):
        """Forward pass of the GraphBackbone."""
        pass

class MLPBackbone(Backbone):
    """Wrap a sequence MLP over feature and thermodynamic-control channels.

    Time tensors shaped ``(N,)``, ``(N, 1)``, or ``(N, 1, 1)`` are normalized
    to one scalar per batch item before the model call. Outputs are returned on
    the CPU.
    """
    def __init__(
        self,
        model,
        lr=1e-3,
        optim=None,
        scheduler=None,
        eval_mode="train",
        self_condition=False,
    ):
        super().__init__(
            model=model,
            data_shape=0,
            target_shape=0,
            num_dims=3,        # <— expect (N, C, L)
            lr=lr,
            optim=optim,
            scheduler=scheduler,
            interpolate=False,
        )
        self.eval_mode = eval_mode
        self.self_condition = self_condition

    def _coerce_time_1d(self, t: torch.Tensor) -> torch.Tensor:
        """Convert a batch-first time tensor to shape ``(N,)``."""
        if t.dim() == 1:
            return t
        return t.view(t.size(0), -1)[:, 0]

    def get_self_condition(self, data, t):
        """Return an optional preliminary joint-state prediction."""
        t1d = self._coerce_time_1d(t).to(self.device)
        if self.eval_mode == "train" and self.self_condition:
            if torch.rand(1) < 0.5:
                with torch.no_grad():
                    return self.model(x=data.to(self.device), time=t1d)
            else:
                return None
        elif self.eval_mode == "sample" and self.self_condition:
            return self.model(x=data.to(self.device), time=t1d)
        else:
            return None

    def forward(self, batch, t):
        """Predict the joint state without flattening channel or length axes."""
        x = batch.to(self.device)
        t1d = self._coerce_time_1d(t).to(self.device)

        x_self = self.get_self_condition(x, t)
        out = self.model(x=x, time=t1d, x_self_cond=x_self)
        return out.to("cpu")
