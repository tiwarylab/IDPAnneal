"""
validation/helpers.py  --  shared helpers for the IDPAnneal validation analysis.

The validation notebooks compare three ensembles, all in the SAME SPIB latent
space (validation MD is projected through the training-MD SPIB):
    training.pkl        format 1: Dict[temp][idx][prop]   (training MD, SPIB-native)
    validation.pkl      format 1: Dict[temp][idx][prop]   (longer independent MD,
                                                            SPIB-projected)
    idpanneal_<seed>.pkl  format 2: Dict[temp][prop]        (generated + backmapped)

Properties: rg, e2e, asph, dssp (frames x residues, raw 8-state codes),
spib1, spib2, spib_label. Secondary-structure fractions are derived HERE from the
raw dssp codes.
"""

import pickle
import numpy as np


# ---------------- user's exact helper functions ----------------
def dssp_to_fractions(dssp):
    """Per-frame, per-residue secondary-structure indicators from DSSP codes.
    Helix: H,G,I   alpha-helix: H   Beta: E,B   Coil: everything else."""
    dssp = np.asarray(dssp).astype(str)
    helix = np.isin(dssp, ["H", "G", "I"]).astype(float)
    a_helix = np.isin(dssp, ["H"]).astype(float)
    beta = np.isin(dssp, ["E", "B"]).astype(float)
    coil = (~np.isin(dssp, ["H", "G", "I", "E", "B"])).astype(float)
    return helix, a_helix, coil, beta


def spib_labels_unique(spib_labels):
    """Global SPIB state index per frame (column of the one-hot label)."""
    c_array = np.where(spib_labels == 1)[1]
    return [col for col in c_array]
# ---------------------------------------------------------------


def load_pkl(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def pool_format1(data, temp, prop):
    """Concatenate a property across all idx (centers) at one temperature,
    from a format-1 dict (training/validation)."""
    parts = [np.asarray(data[temp][idx][prop]) for idx in sorted(data[temp])]
    return np.concatenate(parts, axis=0)


def get_property(data, temp, prop):
    """Property array at a temperature, from either format. Format 1 pools over
    idx; format 2 returns the flat array."""
    entry = data[temp]
    if isinstance(next(iter(entry.values())), dict):   # format 1 (idx -> props)
        return pool_format1(data, temp, prop)
    return np.asarray(entry[prop])                     # format 2


def ss_fractions_per_frame(dssp):
    """Per-frame helix/alpha/coil/beta FRACTION (mean over residues) from raw
    dssp codes -- one value per frame for each class."""
    helix, a_helix, coil, beta = dssp_to_fractions(dssp)
    return {"helix": helix.mean(axis=1), "alpha_helix": a_helix.mean(axis=1),
            "coil": coil.mean(axis=1), "beta": beta.mean(axis=1)}


def block_stats(values, n_blocks=5):
    """Mean and block-averaged SEM of a 1D array."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) < n_blocks:
        return float(values.mean()), float(values.std() / max(np.sqrt(len(values)), 1))
    blocks = np.array_split(values, n_blocks)
    means = np.array([b.mean() for b in blocks])
    return float(values.mean()), float(means.std(ddof=1) / np.sqrt(n_blocks))


def state_populations(spib_label, states=None):
    """Fractional population per SPIB state."""
    spib_label = np.asarray(spib_label)
    if states is None:
        states = np.unique(spib_label)
    return {int(s): float((spib_label == s).mean()) for s in states}


# =========================================================================== #
# run-directory loading  (added for the validation figures)
# =========================================================================== #
import os as _os
from pathlib import Path as _Path


def load_run_dir(gen_dir, seeds=(0, 42, 123),
                 training="training.pkl", validation="validation.pkl",
                 idpanneal="idpanneal_{seed}.pkl", require_validation=False):
    """The three ensembles for one system, from its module-5 output directory.

        runs/<system>/<run_id>/generation_and_backmapping/
            training.pkl           --reference-only
            validation.pkl         --validation      (optional)
            idpanneal_<seed>.pkl   one per seed

    Returns (training, validation_or_None, [idpanneal per seed]). Without
    validation.pkl the figures fall back to comparing against the training
    reference, so a system can be inspected before its longer MD finishes.
    """
    d = _Path(gen_dir)
    tr = load_pkl(d / training)
    va = None
    if (d / validation).exists():
        va = load_pkl(d / validation)
    elif require_validation:
        raise FileNotFoundError(f"no {validation} in {d}")
    else:
        print(f"[load] no {validation} in {d} -- comparing against training MD")
    idp = []
    for s in seeds:
        p = d / idpanneal.format(seed=s)
        if not p.exists():
            raise FileNotFoundError(f"missing {p}")
        idp.append(load_pkl(p))
    return tr, va, idp


def common_temps(*datasets):
    """Temperatures present in every dataset passed (None is ignored)."""
    sets = [set(d.keys()) for d in datasets if d is not None]
    return sorted(set.intersection(*sets)) if sets else []


def all_states(*datasets):
    """Every SPIB state seen in any dataset, at any temperature.

    The population of a state has to be computed against the SAME state list
    everywhere, or a state absent from one ensemble silently shifts the
    others' indices."""
    states = set()
    for d in datasets:
        if d is None:
            continue
        for T in d:
            states.update(np.unique(get_property(d, T, "spib_label")).tolist())
    return sorted(int(s) for s in states)


def populations_by_temp(data, temps, states):
    """(len(temps), len(states)) array of populations in %, against a fixed
    state list."""
    out = np.zeros((len(temps), len(states)))
    for i, T in enumerate(temps):
        lab = get_property(data, T, "spib_label")
        for j, s in enumerate(states):
            out[i, j] = np.mean(lab == s) * 100
    return out


def seed_populations(idp_seeds, temps, states):
    """(mean, sem) population arrays over seeds, each (len(temps), len(states))."""
    stack = np.array([populations_by_temp(s, temps, states) for s in idp_seeds])
    sem = stack.std(axis=0, ddof=1) / np.sqrt(len(stack)) if len(stack) > 1 \
        else np.zeros_like(stack[0])
    return stack.mean(axis=0), sem
