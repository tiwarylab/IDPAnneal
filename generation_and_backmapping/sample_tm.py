"""Sample a trained one-dimensional expTM checkpoint."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm.auto import tqdm

import os
import sys
# the shared thermodynamic-maps package: src/ (tm.*) + runfile/ (train_tm) live in
# module 4. PYTHONPATH carries src/; add runfile/ so train_tm imports here too.
_TM_PKG = os.environ.get("TM_PKG_DIR")
if _TM_PKG:
    sys.path.insert(0, os.path.join(_TM_PKG, "src"))
    sys.path.insert(0, os.path.join(_TM_PKG, "runfile"))

from tm.core.diffusion_model import DiffusionSampler
from tm.core.loader import scale_pressure, scale_temperature

from train_tm import build_components, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a trained latent-space expTM model.",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/original_training/run_metadata.pt"),
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--sample-temperatures",
        type=float,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--sample-pressures",
        type=float,
        nargs="+",
        required=True,
    )
    parser.add_argument("--num-samples", type=int, default=100_000)
    parser.add_argument("--sample-batch-size", type=int, default=2_50)
    parser.add_argument("--control-strength", type=float, default=1.0)
    parser.add_argument("--likelihood", action="store_true")
    parser.add_argument("--n-noise-vecs", type=int, default=4)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/samples"),
    )
    args = parser.parse_args()
    if args.num_samples <= 0 or args.sample_batch_size <= 0:
        parser.error("sample counts must be positive")
    if args.control_strength < 0:
        parser.error("--control-strength cannot be negative")
    if args.n_noise_vecs <= 0:
        parser.error("--n-noise-vecs must be positive")
    return args


def run(args: argparse.Namespace) -> None:
    metadata = torch.load(
        args.metadata,
        map_location="cpu",
        weights_only=False,
    )
    model_args = SimpleNamespace(
        model_dim=int(metadata["model_dim"]),
        num_resolutions=int(metadata["num_resolutions"]),
        diffusion_timesteps=int(metadata["diffusion_timesteps"]),
        learning_rate=float(metadata["learning_rate"]),
    )
    seed_everything(int(metadata["seed"]))
    backbone, diffusion, prior = build_components(
        model_args,
        list(metadata["sample_shape"]),
    )
    backbone.load_model(
        args.model_dir,
        epoch="latest",
        identifier=metadata["checkpoint_id"],
    )
    backbone.eval_mode = "sample"
    backbone.model.eval()
    sampler = DiffusionSampler(
        diffusion_process=diffusion,
        backbone=backbone,
        loader=None,
        prior=prior,
        network_pred_type="noise",
        sample_dir=args.output_dir,
    )

    training_temperatures = np.asarray(
        metadata["physical_temperatures"],
        dtype=np.float64,
    )
    training_pressures = np.asarray(
        metadata["training_pressures"],
        dtype=np.float64,
    )
    sample_temperatures = np.asarray(
        args.sample_temperatures,
        dtype=np.float64,
    )
    sample_pressures = np.asarray(args.sample_pressures, dtype=np.float64)
    scaled_temperatures = scale_temperature(
        sample_temperatures,
        float(training_temperatures.min()),
        float(training_temperatures.max()),
        float(metadata["scaled_temperature_min"]),
        float(metadata["scaled_temperature_max"]),
    )
    scaled_pressures = scale_pressure(
        sample_pressures,
        float(training_pressures.min()),
        float(training_pressures.max()),
    )

    num_batches = math.ceil(args.num_samples / args.sample_batch_size)
    for physical_temperature, scaled_temperature in zip(
        sample_temperatures,
        scaled_temperatures,
    ):
        for physical_pressure, scaled_pressure in zip(
            sample_pressures,
            scaled_pressures,
        ):
            for batch_index in tqdm(
                range(num_batches),
                desc=(
                    f"Sampling T={physical_temperature:g}, "
                    f"P={physical_pressure:g}"
                ),
            ):
                batch_size = min(
                    args.sample_batch_size,
                    args.num_samples
                    - batch_index * args.sample_batch_size,
                )
                sampler.sample_batch(
                    x0="prior",
                    mode="reverse",
                    gamma=args.control_strength,
                    batch_size=batch_size,
                    pressures=float(scaled_pressure),
                    temperatures=float(scaled_temperature),
                    likelihood=args.likelihood,
                    n_noise_vecs=args.n_noise_vecs,
                    save_prefix="samples",
                    save_idx=batch_index,
                    physical_temperature=float(physical_temperature),
                    physical_pressure=float(physical_pressure),
                )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
