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
