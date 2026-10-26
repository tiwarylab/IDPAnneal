"""Training and sampling orchestration for expTM.

The classes connect a joint-state dataset, VP transport, prediction backbone,
and exponentially tilted thermodynamic reference. A sample represents
``(x, eta)`` with ``eta = (alpha, beta^{-1})`` through feature,
thermal-fluctuation, and mean-control channels.

For API compatibility, datasets yield
``(index, temperatures, pressures, sample)``. ``temperatures`` denotes the
model variance proportional to ``beta^{-1}``, while ``pressures`` denotes the
completed-square Gaussian mean used by the current NPT-oriented interface.
"""

import torch
import os
import numpy as np
from torch.func import vmap, jvp

import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class DiffusionModel:
    """Bind the components of a discrete expTM map."""

    def __init__(
        self,
        diffusion_process,
        backbone,
        loader,
        prior,
        network_pred_type,
    ):
        """
        Initialize a DiffusionModel.

        Args:
            diffusion_process: Object implementing ``kernel`` and exposing a
                discrete time grid.
            backbone: Callable prediction-model wrapper.
            loader: Dataset containing the joint thermodynamic state.
            prior: Tilted thermodynamic reference implementing ``sample`` and,
                for likelihood calculations, ``log_likelihood``.
            network_pred_type: ``"noise"`` or ``"x0"``.
        """
        self.loader = loader
        self.BB = backbone
        self.DP = diffusion_process
        self.pred_type = network_pred_type
        self.prior = prior

    def noise_batch(self, b_t, t, prior, **prior_kwargs):
        """Map clean joint states to a randomly selected forward marginal.

        The returned ``noise`` is a draw from the requested thermodynamic
        reference, not necessarily a unit Gaussian.

        Args:
            b_t: Clean input tensor shaped ``(B, C, spatial...)``.
            t: Integer time indices shaped ``(B,)``.
            prior: Thermodynamically parameterized reference distribution.
            **prior_kwargs: Arguments forwarded to ``prior.sample``.
        """
        x, noise, _ = self.DP.kernel(
            "jump",
            b_t,
            t,
            prior,
            likelihood=False,
            **prior_kwargs,
        )
        return x, noise

    def denoise_batch(self, b_t, t):
        """Predict the clean joint state and its reference-noise component.

        Args:
            b_t: Noised input tensor.
            t: Integer time indices shaped ``(B,)``.
        """
        x, noise, _ = self.DP.kernel(
            "reverse_jump",
            b_t,
            t,
            self.BB,
            self.pred_type,
        )
        return x, noise

    def sample_times(self, num_times):
        """Sample ``num_times`` training indices from ``[0, T - 2]``."""
        return torch.randint(
            low=0, high=self.DP.num_diffusion_timesteps-1, size=(num_times,)
        ).long()

    @staticmethod
    def get_adjacent_times(times, reverse=False):
        """
        Pair a one-dimensional time grid into adjacent scalar tensors.

        Forward pairs are ``(0, 1), ..., (T-2, T-1)``. Reverse pairs are
        ``(T-1, T-2), ..., (1, 0)``.
        """
        if reverse:
            rev = times.flip(0)          # e.g. [T-1, ..., 0]
            return list(zip(rev[:-1], rev[1:]))   # (T-1,T-2), ..., (1,0)
        else:
            return list(zip(times[:-1], times[1:]))



class DiffusionTrainer(DiffusionModel):
    """Train the reverse map on the joint state ``(x, alpha, beta^{-1})``.

    The training and optional test datasets must yield four values per item:
    ``(index, temperatures, pressures, sample)``. Optimization is performed
    through ``backbone.optim``; the ``optim``, ``scheduler``, and ``device``
    constructor arguments are currently retained for API compatibility but are
    not used directly.
    """

    def __init__(
        self,
        diffusion_process,
        backbone,
        train_loader,
        prior,
        network_pred_type='noise',
        model_dir=None,
        test_loader = None,
        optim=None,
        scheduler=None,
        device=0,
        identifier="model",
        train_sampler=None,
        test_sampler=None,
    ):
        """
        Initialize a DiffusionTrainer.

        Args:
            diffusion_process: Configured diffusion process.
            backbone: Trainable backbone wrapper.
            train_loader: Dataset yielding an index, thermal variance,
                mean-shifting control, and joint-state sample.
            prior: Exponentially tilted thermodynamic reference.
            network_pred_type: Training target, ``"noise"`` or ``"x0"``.
            model_dir: Optional checkpoint directory.
            test_loader: Optional dataset with the same item contract.
            optim: Reserved; optimization uses ``backbone.optim``.
            scheduler: Reserved; scheduling uses ``backbone.scheduler``.
            device: Reserved for API compatibility.
            identifier: Checkpoint filename prefix.
            train_sampler: Optional PyTorch sampler for the training dataset.
            test_sampler: Optional PyTorch sampler for the test dataset.
        """
        super().__init__(
            diffusion_process,
            backbone,
            train_loader,
            prior,
            network_pred_type,
        )

        self.model_dir = model_dir
        if self.model_dir:
            os.makedirs(self.model_dir, exist_ok=True)
        self.identifier = identifier
        self.test_loader = test_loader
        self.train_loader = train_loader
        self.train_losses = []
        self.test_losses = []
        self.train_sampler = train_sampler
        self.test_sampler = test_sampler

        if self.test_loader is not None: logger.info("From DiffusionTrainer: Test loader found")
        else: logger.info("From DiffusionTrainer: No test loader. Ignoring")

    def loss_function(self, e, e_pred, loss_type="l2", weights=None):
        """Compute a configured error between target and prediction.

        Args:
            e: Target tensor with batch as its first dimension.
            e_pred: Prediction with the same shape as ``e``.
            loss_type: One of ``"l1"``, ``"l2"``, ``"VLB"``, or
                ``"smooth_l1"``.
            weights: Per-sample weights used by the L2 implementation.

        Returns:
            Scalar loss tensor.

        Note:
            The L1 and VLB branches currently reference undefined local names;
            ``"l2"`` and ``"smooth_l1"`` are the usable implementations.
        """
        def l1_loss(e, e_pred, weights):
            return (e - e_pred).abs().sum(sum_indices)

        def l2_loss(e, e_pred, weights):
            axes=tuple(list(np.arange(len(e.shape)-1)+1))
            l2_norm = (e - e_pred).pow(2).sum(axes).pow(0.5)
            weighted_loss = (l2_norm*weights).mean()
            return weighted_loss
            # else:
                # return (e - e_pred).pow(2).sum(axes).pow(0.5).mean()
                
                

        def VLB_loss(e, e_pred, weights):
            return (weight * ((e - e_pred).pow(2).sum(sum_indices)).pow(0.5)).mean()

        def smooth_l1_loss(e, e_pred, weights):
            return torch.nn.functional.smooth_l1_loss(e, e_pred)

        loss_dict = {"l1": l1_loss, "l2": l2_loss, "VLB": VLB_loss, "smooth_l1": smooth_l1_loss}

        return loss_dict[loss_type](e, e_pred, weights)

    def train(
        self,
        num_epochs,
        grad_accumulation_steps=1,
        print_freq=None,
        batch_size=128,
        loss_type="l2",
        checkpoint_interval=0,
    ):
        """
        Train for a fixed number of epochs.

        Args:
            num_epochs (int): Number of training epochs.
            grad_accumulation_steps (int): Number of gradient accumulation steps.
            print_freq (int): Frequency of printing training progress.
            batch_size (int): Batch size.
            loss_type (str): Type of loss function.

        Note:
            Incomplete final training batches are skipped. Checkpoints are
            saved as ``<identifier>_latest.pt`` each epoch when ``model_dir`` is
            set; with ``checkpoint_interval`` > 0, ``<identifier>_<epoch>.pt`` is
            also kept every ``checkpoint_interval`` epochs and at the final epoch.
        """

        train_loader = torch.utils.data.DataLoader(
            self.train_loader,
            batch_size=batch_size,
            sampler=self.train_sampler,
            shuffle=False,
            pin_memory=True
        )
        if self.test_loader:
            test_loader = torch.utils.data.DataLoader(
                self.test_loader,
                batch_size=batch_size,
                sampler=self.test_sampler,
                shuffle=False,
                pin_memory=True
            )

        for epoch in range(num_epochs):
            epoch_train_loss = []
            epoch += self.BB.start_epoch
            for i, (index, temperatures, pressures, b) in enumerate(train_loader, 0):
                if b.size(0) != batch_size:
                    continue
                t = self.sample_times(b.size(0))
                target, output = self.train_step(
                    b,
                    t,
                    self.prior,
                    batch_size=len(b),
                    pressures=pressures,
                    temperatures=temperatures,
                    sample_type="from_data",
                )
                energy_no_offset = temperatures[:,0,0].squeeze()
                weights = torch.ones_like(energy_no_offset)
                loss = (
                    self.loss_function(
                        target,
                        output,
                        loss_type=loss_type,
                        weights=weights,
                    )
                    / grad_accumulation_steps
                )

                if i % grad_accumulation_steps == 0:
                    self.BB.optim.zero_grad()
                    epoch_train_loss.append(loss.detach().cpu().numpy())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.BB.model.parameters(), 1.)
                    self.BB.optim.step()

                if print_freq:
                    if i % print_freq == 0:
                        print(f"step: {i}, loss {loss.detach():.3f}")

            if self.test_loader:
                with torch.no_grad():
                    epoch_test_loss = []
                    for i, (index, temperatures, pressures, b) in enumerate(test_loader, 0):
                        t = self.sample_times(b.size(0))
                        target, output = self.train_step(
                            b,
                            t,
                            self.prior,
                            batch_size=len(b),
                            pressures=pressures,
                            temperatures=temperatures,
                            sample_type="from_data",
                        )
                        loss = self.loss_function(target, output, loss_type=loss_type)
                        epoch_test_loss.append(loss.detach().cpu().numpy())

            self.train_losses.append(np.mean(epoch_train_loss))
            if self.test_loader:
                self.test_losses.append(np.mean(epoch_test_loss))
                print(
                    f"epoch: {epoch} | "
                    f"train loss: {self.train_losses[-1]:.3f} | "
                    f"test loss: {self.test_losses[-1]:.3f}"
                )
            else:
                print(f"epoch: {epoch} | train loss: {self.train_losses[-1]:.3f}")

            if self.model_dir:
                self.BB.save_state(self.model_dir, 'latest', identifier=self.identifier)
                # also keep periodic epoch checkpoints (not just the rolling latest)
                if checkpoint_interval and (
                    (epoch + 1) % checkpoint_interval == 0
                    or (epoch + 1) == num_epochs
                ):
                    self.BB.save_state(
                        self.model_dir, epoch + 1, identifier=self.identifier
                    )

    def train_step(self, b, t, prior, **kwargs):
        """Construct one denoising objective for the joint expTM state.

        Args:
            b: Clean feature and thermodynamic-control channels.
            t: Sampled integer time indices.
            prior: Tilted thermodynamic reference distribution.
            **kwargs: Arguments forwarded to the prior.

        Returns:
            ``(noise, predicted_noise)`` for noise prediction, or
            ``(clean_batch, predicted_x0)`` for clean-data prediction.
        """
        b_t, noise = self.noise_batch(b, t, prior, **kwargs)
        b_0, noise_pred = self.denoise_batch(b_t, t)
        if self.pred_type == "noise":
            return noise, noise_pred
        elif self.pred_type == "x0":
            return b, b_0


class DiffusionSampler(DiffusionModel):
    """Transport joint states between ensemble data and the tilted reference."""

    def __init__(
        self,
        diffusion_process,
        backbone,
        loader,
        prior,
        network_pred_type='noise',
        sample_dir=None,
    ):
        """
        Initialize a DiffusionSampler.

        Args:
            diffusion_process: Configured diffusion process.
            backbone: Prediction backbone.
            loader: Dataset associated with the learned thermodynamic map.
            prior: Tilted reference used to initialize reverse samples and
                evaluate endpoint densities.
            network_pred_type: ``"noise"`` or ``"x0"``.
            sample_dir: Optional directory used by :meth:`save_batch`.
        """
        super().__init__(
            diffusion_process,
            backbone,
            loader,
            prior,
            network_pred_type,
        )
        self.sample_dir = sample_dir
        if self.sample_dir:
            os.makedirs(self.sample_dir, exist_ok=True)

    def build_channel_dict_temp(self, prior, temperature):
        """Map every thermal-control channel to ``temperature``."""
        return {
            channel: temperature
            for channel in prior.channels_info["fluctuation"]
        }

    def build_channel_dict_pres(self, prior, pressure):
        """Map every mean-control channel to ``pressure``."""
        return {
            channel: pressure
            for channel in prior.channels_info["mean"]
        }

    def _xt_and_divergence(self, xt, step_fn, n_vecs=4):
        """Advance the joint state and estimate the map's Jacobian trace."""
        # Draw all probe vectors at once  (n_vecs, batch, …)
        v = torch.randn((n_vecs, *xt.shape), device=xt.device)
    
        # vmap runs *one* forward of f and re-uses its intermediates
        (xt_next, Jv) = vmap(
            lambda v_i: jvp(step_fn, (xt,), (v_i,)),
            randomness='same'
        )(v)                                  # shapes: (n_vecs, batch, …)
    
        # xt_next is repeated n_vecs times; pick the first
        xt_next = xt_next[0]
    
        div = (Jv * v).flatten(2).sum(2).mean(0)   # avg over probes → (batch,)
        return xt_next.detach(), div.detach()


    def sample_batch(
        self,
        x0='prior',
        mode='reverse',
        likelihood=False,
        control_dict=None,
        gamma=1.0,
        network_pred_type='noise',
        n_noise_vecs=10,
        save_prefix=None,
        save_idx=0,
        physical_temperature=None,
        physical_pressure=None,
        **prior_kwargs
    ):
        """Transport a batch between data and the thermodynamic reference.

        Reverse mode starts from the tilted Gaussian at requested
        ``(alpha, beta^{-1})`` and generates ensemble samples. Forward mode
        maps supplied ensemble samples toward the reference. When likelihood
        tracking is enabled, the Jacobian-trace integral supplies the density
        correction along this learned map.
    
        Args:
            x0: Initial joint state. Use ``"prior"`` to draw the tilted
                reference in reverse mode; forward mode requires data.
            mode: ``"forward"`` or ``"reverse"``.
            likelihood: Whether to integrate divergence and evaluate endpoint
                prior likelihoods.
            control_dict: Optional target values for explicit ``eta`` channels.
                When omitted in reverse mode, it is built from the prior's
                thermal and mean channel definitions.
            gamma: Control strength used by :meth:`VPDiffusion.step`.
            network_pred_type: ``"noise"`` or ``"x0"``.
            n_noise_vecs: Number of Hutchinson probe vectors used when
                likelihood tracking is enabled.
            save_prefix: Optional filename prefix. Requires ``sample_dir``.
            save_idx: Integer suffix used with ``save_prefix``.
            physical_temperature: Optional physical label used in the path.
            physical_pressure: Optional physical label used in the path.
            **prior_kwargs: Reference-distribution arguments. ``batch_size`` is
                required; the tilted prior also requires model thermal
                variances and completed-square means through the legacy
                ``temperatures`` and ``pressures`` names.
    
        Returns:
            Dictionary containing ``target`` and ``prior`` NumPy arrays. When
            ``likelihood`` is true, it also contains ``delta_log_pq``,
            ``log_q``, and ``log_p`` tensors.
        """
        if mode not in {'forward', 'reverse'}:
            raise ValueError("mode must be 'forward' or 'reverse'")

        if control_dict is None and mode == "reverse":
            control_dict = {}
            if "temperatures" in prior_kwargs:
                control_dict.update(
                    self.build_channel_dict_temp(
                        self.prior,
                        prior_kwargs["temperatures"],
                    )
                )
            if "pressures" in prior_kwargs:
                control_dict.update(
                    self.build_channel_dict_pres(
                        self.prior,
                        prior_kwargs["pressures"],
                    )
                )
    
        # Reverse transport begins at the thermodynamic reference; forward
        # transport begins at an observed or generated ensemble state.
        xt, div_list = self._initialize_sample(x0, mode, likelihood, prior_kwargs)

        if mode == 'forward':
            output_dict = {'target': xt.detach().numpy()}
        elif mode == 'reverse':
            output_dict = {'prior': xt.detach().numpy()}
    
        reverse_flag = (mode == 'reverse')
        time_pairs = self.get_adjacent_times(self.DP.times, reverse=reverse_flag)

        temps = prior_kwargs.get("temperatures")
        if torch.is_tensor(temps):
            prior_kwargs["temperatures"] = temps.detach().cpu().numpy()

        pres = prior_kwargs.get("pressures")
        if torch.is_tensor(pres):
            prior_kwargs["pressures"] = pres.detach().cpu().numpy()
    
        for current_time, next_time in time_pairs:
            t_tensor, t_next_tensor = self._create_time_tensors(
                current_time, next_time, prior_kwargs['batch_size']
            )

            def step_fn(x):
                return self.DP.step(
                    x=x,
                    t=t_tensor,
                    t_next=t_next_tensor,
                    prior=self.prior,
                    mode=mode,
                    control_dict=control_dict,
                    gamma=gamma,
                    network_pred_type=network_pred_type,
                    backbone=self.BB,
                    likelihood=likelihood,
                    **prior_kwargs
                )

            if likelihood:
                xt_next, div = self._xt_and_divergence(
                    xt,
                    step_fn,
                    n_vecs=n_noise_vecs,
                )
                div_list.append(div)
                xt = xt_next.detach().requires_grad_(True)
            else:
                xt = step_fn(xt).detach()
        if mode == "forward":
            # The forward endpoint is the learned thermodynamic reference.
            output_dict["prior"] = xt.detach().numpy()                            # (B, C, ...)
        
            if likelihood:
                # Integrate the log-density correction along the forward map.
                div_t   = torch.stack(div_list, dim=0)                    # (T-1, B)
                betas_t = self.DP.betas[1:].to(div_t)                     # (T-1,)
                delta_log_pq = torch.trapz(div_t, betas_t, dim=0)         # (B,)
                output_dict["delta_log_pq"] = delta_log_pq
        
                # Evaluate the tilted reference density at the endpoint.
                log_q = self.prior.log_likelihood(
                    output_dict["prior"],
                    prior_kwargs["pressures"],
                    prior_kwargs["temperatures"],
                )
                output_dict["log_q"] = log_q
        
                # Change of variables gives the data-space model density.
                output_dict["log_p"] = log_q + delta_log_pq               # (B,)

                
        elif mode == 'reverse':
            output_dict['target'] = xt.detach().numpy()
            if likelihood:
                div_t   = torch.stack(div_list, dim=0)                    # (T-1, B)
                betas_t = self.DP.betas[1:].to(div_t)                     # (T-1,)
                delta_log_pq = torch.trapz(div_t, betas_t.flip(0), dim=0)

                output_dict['delta_log_pq'] = delta_log_pq
                log_q = self.prior.log_likelihood(
                    output_dict['prior'],
                    prior_kwargs['pressures'],
                    prior_kwargs['temperatures'],
                )
                output_dict['log_q'] = log_q
                output_dict['log_p'] = log_q + delta_log_pq
    
        if save_prefix is not None:
            self.save_batch(
                output_dict,
                save_prefix=save_prefix,
                temperature=physical_temperature,
                pressure=physical_pressure,
                save_idx=save_idx,
            )

        return output_dict


    def _initialize_sample(self, x0, mode, likelihood, prior_kwargs):
        """Choose the data-space or reference-space endpoint for transport.
    
        Args:
            x0: Data-space state or ``"prior"``.
            mode: ``"forward"`` maps data to the reference; ``"reverse"``
                maps the reference to ensemble data.
            likelihood (bool): Whether to compute likelihood-related quantities.
            prior_kwargs: Thermodynamic controls passed to the tilted prior.
    
        Returns:
            tuple:
                - torch.Tensor: Initialized sample tensor.
                - list: Empty list for storing divergence values.
        """
        div_list = []
    
        if mode == 'reverse':
            if isinstance(x0, str) and x0 == "prior":
                xt = self.prior.sample(**prior_kwargs)
            else:
                xt = x0
        elif mode == 'forward':
            if isinstance(x0, str) and x0 == "prior":
                raise ValueError("Initial sample x0 must be provided in forward mode")
            xt = x0
        if likelihood:
            xt = xt.clone().detach().requires_grad_(True)
    
        return xt, div_list
    
    
    def _create_time_tensors(self, current_time, next_time, batch_size):
        """
        Create tensors filled with the current and next time steps.
    
        Args:
            current_time (int): Current time step.
            next_time (int): Next time step.
            batch_size (int): Size of the batch.
    
        Returns:
            tuple:
                - torch.Tensor: Tensor filled with current_time.
                - torch.Tensor: Tensor filled with next_time.
        """
        t = torch.full((batch_size,), current_time, dtype=torch.long)
        t_next = torch.full((batch_size,), next_time, dtype=torch.long)
        return t, t_next
    
    def save_batch(self, batch, save_prefix, temperature=None, pressure=None, save_idx=0):
        """Save a complete sampler output dictionary as compressed NumPy data.

        Args:
            batch: Mapping returned by :meth:`sample_batch`.
            save_prefix (str): Prefix for saving.
            temperature: Optional physical temperature label.
            pressure: Optional physical pressure label.
            save_idx (int): Index for saving.

        Raises:
            ValueError: If ``sample_dir`` was not configured.

        Returns:
            Path to the saved ``.npz`` file.
        """
        if self.sample_dir is None:
            raise ValueError("sample_dir must be configured to save samples")

        labels = []
        if temperature is not None:
            labels.append(f"T={temperature:g}")
        if pressure is not None:
            labels.append(f"P={pressure:g}")
        save_path = os.path.join(self.sample_dir, "_".join(labels))
        os.makedirs(save_path, exist_ok=True)
        output_path = os.path.join(
            save_path,
            f"{save_prefix}_idx={save_idx}.npz",
        )
        arrays = {
            key: value.detach().cpu().numpy()
            if torch.is_tensor(value)
            else np.asarray(value)
            for key, value in batch.items()
        }
        np.savez_compressed(output_path, **arrays)
        return output_path
