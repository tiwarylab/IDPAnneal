"""
prep_spib.py  --  module 4 (learning_thermodynamics) SPIB preparation.

Reads AMINO's selected-order-parameter colvars (colvar_<i>_<T>.npy, produced by
the AMINO stage), generates SPIB's initial state labels via PCA + KMeans, and
writes a ready-to-run config.ini pointing at the colvars + labels.

This is the SPIB-specific prep (moved out of the AMINO stage). AMINO owns "which
order parameters + their values"; SPIB owns labels + config + training.

Inputs (from the AMINO stage output dir):
    colvar_<i>_<T>.npy        scaled selected-OP time series per (center, temp)
Outputs (into the SPIB output dir):
    pca_labels/labels_<n>_pca.npy   one-hot initial state labels (one per traj)
    config.ini                       auto-filled from discovered colvars
    (training results land in SPIB_*/ when test_model_advanced.py runs)
"""

import os
import sys
import glob
import argparse
import configparser
import numpy as np


def discover_colvars(amino_dir, temps=None):
    """Find colvar_<i>_<T>.npy in the AMINO output dir, ordered temp-major then
    center (matching the original notebook's concatenation order:
    all centers at T0, then all centers at T1, ...). Returns (ordered_paths,
    temps_used, centers)."""
    files = glob.glob(os.path.join(amino_dir, "colvar_*_*.npy"))
    if not files:
        # run_amino.py writes the scaled colvars one level down
        files = glob.glob(os.path.join(amino_dir, "spib_inputs", "colvar_*_*.npy"))
    if not files:
        raise FileNotFoundError(
            f"no colvar_<i>_<T>.npy in {amino_dir} or {amino_dir}/spib_inputs "
            "(run AMINO first)")
    # parse (center, temp)
    parsed = {}
    for f in files:
        base = os.path.basename(f)[:-4]            # colvar_<i>_<T>
        _, i, T = base.split("_")
        parsed[(int(T), int(i))] = f
    all_temps = sorted({T for (T, i) in parsed})
    if temps:
        all_temps = [t for t in [int(x) for x in temps] if t in all_temps]
    centers = sorted({i for (T, i) in parsed})
    ordered = []
    for T in all_temps:
        for i in centers:
            if (T, i) in parsed:
                ordered.append(parsed[(T, i)])
    return ordered, all_temps, centers


def pca_kmeans_labels(colvar_list, n_comp=50, num_init_labels=100, seed=42, do_pca=True):
    """KMeans initial labels on the pooled colvars, one-hot per trajectory. do_pca:
    PCA(n_comp) first (raw/AMINO features); False when the colvars are already
    PCA-reduced (reduce=pca) -> KMeans only, no second PCA."""
    from sklearn.cluster import KMeans
    pooled = np.concatenate(colvar_list)
    if do_pca:
        from sklearn.decomposition import PCA
        pooled = PCA(n_components=min(n_comp, pooled.shape[1])).fit_transform(pooled)
    km = KMeans(n_clusters=num_init_labels, random_state=seed, n_init=10).fit(pooled)
    onehot = np.eye(num_init_labels, dtype=np.int8)[km.labels_]
    labels, start = [], 0
    for tr in colvar_list:
        stop = start + tr.shape[0]
        labels.append(onehot[start:stop, :]); start = stop
    return labels


def write_config(template, out_ini, colvar_paths, label_paths, overrides):
    """Fill the config template: data lists + any Model/Training overrides."""
    cfg = configparser.ConfigParser(allow_no_value=True)
    cfg.optionxform = str
    cfg.read(template)
    cfg.set("Data", "traj_data", "[" + ",".join(colvar_paths) + "]")
    cfg.set("Data", "initial_labels", "[" + ",".join(label_paths) + "]")
    for (sec, key), val in overrides.items():
        if cfg.has_section(sec):
            cfg.set(sec, key, val)
    with open(out_ini, "w") as fh:
        cfg.write(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="spib.yaml")
    ap.add_argument("--amino-dir", default=None, help="AMINO colvar dir (overrides config)")
    ap.add_argument("--out-dir", default=None, help="SPIB output dir (overrides config)")
    ap.add_argument("--dt", default=None, help="override the config's lag; writes dt=[DT]")
    ap.add_argument("--beta", default=None, help="override the config's beta; writes beta=[BETA]")
    ap.add_argument("--labels-from", default=None,
                    help="reuse the pca_labels/ in this dir instead of recomputing them "
                         "(screening sub-dirs share one label set)")
    a = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(open(a.config))
    amino_dir = a.amino_dir or cfg.get("feature_dir") or cfg.get("amino_colvar_dir")
    out_dir = a.out_dir or cfg.get("out_dir")
    if not amino_dir or not out_dir:
        raise SystemExit("ERROR: set feature_dir (or amino_colvar_dir) and out_dir (config or CLI)")
    os.makedirs(out_dir, exist_ok=True)
    features = str(cfg.get("features", "amino")).lower()

    colvar_paths, temps, centers = discover_colvars(amino_dir, cfg.get("temps"))
    print(f"[spib-prep] {len(colvar_paths)} colvars  temps={temps} centers={centers}")

    # Initial state labels: explicit reuse only (--labels-from, for screening sub-dirs);
    # otherwise compute here. Producers no longer bake labels -- SPIB prep owns labeling.
    labels_src = a.labels_from
    if labels_src:
        src = os.path.abspath(labels_src)
        label_paths = [os.path.join(src, f"labels_{n}_pca.npy")
                       for n in range(len(colvar_paths))]
        missing = [p for p in label_paths if not os.path.isfile(p)]
        if missing:
            raise SystemExit(f"ERROR: --labels-from {src} is missing {len(missing)} "
                             f"label file(s), e.g. {os.path.basename(missing[0])}")
        link = os.path.join(out_dir, "pca_labels")
        if not os.path.exists(link):
            os.symlink(src, link)       # analyze_spib.py reads pca_labels/ from the run dir
        print(f"[spib-prep] reusing {len(label_paths)} labels from {src}")
    else:
        colvar_list = [np.load(p) for p in colvar_paths]
        # colvars already PCA-reduced by the producer (reduce=pca) -> KMeans only
        man = os.path.join(amino_dir, "feature_manifest.json")
        already_pca = os.path.isfile(man) and json.load(open(man)).get("reduce") == "pca"
        print(f"[spib-prep] colvar shapes: {colvar_list[0].shape} ... x{len(colvar_list)}; "
              f"labels: {'KMeans' if already_pca else 'PCA+KMeans'}")
        labels = pca_kmeans_labels(
            colvar_list,
            n_comp=int(cfg.get("pca_n_comp", 50)),
            num_init_labels=int(cfg.get("num_init_labels", 100)),
            seed=int(cfg.get("random_seed", 42)), do_pca=not already_pca)
        labels_dir = os.path.join(out_dir, "pca_labels")
        os.makedirs(labels_dir, exist_ok=True)
        label_paths = []
        for n, lab in enumerate(labels):
            p = os.path.join(labels_dir, f"labels_{n}_pca.npy")
            np.save(p, lab)
            label_paths.append(p)
        print(f"[spib-prep] wrote {len(label_paths)} PCA-KMeans label files "
              f"({cfg.get('num_init_labels', 100)} initial states)")

    # auto-generate config.ini (absolute paths so SPIB can run from anywhere)
    template = cfg.get("config_template",
                       os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "config.ini.template"))
    overrides = {}
    sp = cfg.get("spib", {})
    for key in ("dt", "d", "encoder_type", "neuron_num1", "neuron_num2"):
        if key in sp:
            overrides[("Model Parameters", key)] = str(sp[key])
    for key in ("batch_size", "beta", "learning_rate", "threshold", "patience",
                "refinements", "lr_scheduler_step_size", "lr_scheduler_gamma",
                "log_interval"):
        if key in sp:
            overrides[("Training Parameters", key)] = str(sp[key])
    for key in ("seed", "UpdateLabel", "SaveTrajResults"):
        if key in sp:
            overrides[("Other Controls", key)] = str(sp[key])
    if a.dt is not None:
        overrides[("Model Parameters", "dt")] = f"[{a.dt}]"
    if a.beta is not None:
        overrides[("Training Parameters", "beta")] = f"[{a.beta}]"
    out_ini = os.path.join(out_dir, "config.ini")
    write_config(template, out_ini,
                 [os.path.abspath(p) for p in colvar_paths],
                 [os.path.abspath(p) for p in label_paths], overrides)
    print(f"[spib-prep] wrote config.ini -> {out_ini}")

    # ---- TM manifest: the explicit SPIB -> TM contract ----
    # Each SPIB trajectory index k (in traj_data / colvar_paths order) maps to a
    # temperature (parsed from colvar_<i>_<T>.npy) and pressure (0 by default).
    # TM's loader consumes this instead of re-deriving the file->temperature map.
    import re
    import json
    if not a.labels_from:
        pressures_cfg = cfg.get("pressures")   # optional list aligned with temps
        manifest = []
        for k, p in enumerate(colvar_paths):
            m = re.search(r"colvar_\d+_(\d+)\.npy", os.path.basename(p))
            T = int(m.group(1)) if m else None
            # pressure: from an optional {temp: pressure} map in config, else 0
            P = 0
            if isinstance(pressures_cfg, dict) and T in pressures_cfg:
                P = pressures_cfg[T]
            manifest.append({"traj": k, "temp": T, "pressure": P,
                             "file": os.path.basename(p)})
        with open(os.path.join(out_dir, "tm_manifest.json"), "w") as fh:
            json.dump({"spib_prefix": None, "features": features,
                       "trajectories": manifest}, fh, indent=2)
        print(f"[spib-prep] wrote tm_manifest.json ({len(manifest)} trajectories) "
              f"-> {out_dir}/tm_manifest.json")
    print(f"[spib-prep] done. Next: run SPIB with  test_model_advanced.py -config {out_ini}")


if __name__ == "__main__":
    main()
