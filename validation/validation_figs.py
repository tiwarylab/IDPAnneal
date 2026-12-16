#!/usr/bin/env python3
"""Render the validation figures for one run, headless (PNG files).

Imports the same modules as notebooks/validation_examples.ipynb and calls the
figure drawers, pointing them at a run's generation_and_backmapping/ dir. Each
figure family is guarded independently, so one that cannot be drawn (e.g. a
temperature the generated ensemble does not cover) is skipped with a message and
the rest still render.

Paired panels (Rg vs temperature, the FES grid) compare the generated ensemble
to the MD at each MD temperature, so they need the generated sample_temperatures
to include the MD temperatures. Temperatures the MD never ran are shown on their
own (interpolated / out-of-distribution). The overlap is reported at the top.

  python validation_figs.py --gen-dir <run>/generation_and_backmapping \
      --label "AAQAA3" --seeds 42 --first-resid 1 --resid-range 1-15 \
      [--validation-dir <framework>/validation] [--out-dir <dir>]

Run it in the idp-env, e.g.
  "$MAMBA_BIN" run -p learning_thermodynamics/tools/idp-env python validation_figs.py ...
"""
import argparse, os, sys
import matplotlib
matplotlib.use("Agg")


def _trim_validation(training, validation, hold_out=False, skip=None):
    """Drop leading frames from each validation cell, in memory. With hold_out,
    the count per (temp, idx) is the length of the matching training.pkl cell
    (training was built from the first N frames), so what remains is exactly the
    held-out tail -- the same set --hold-out-training would rebuild. All props in
    a cell are trimmed by the same N, so frames stay row-aligned."""
    import numpy as _np
    dropped = {}
    for temp in list(validation.keys()):
        entry = validation[temp]
        if not (isinstance(entry, dict) and entry and
                all(isinstance(v, dict) for v in entry.values())):
            continue                                    # not format 1; skip
        for idx in list(entry.keys()):
            cell = entry[idx]
            if hold_out:
                tcell = training.get(temp, {}).get(idx) if training else None
                if not tcell:
                    print(f"[figs] WARNING hold-out: no training cell for T={temp} idx={idx}; "
                          f"not trimming it"); continue
                N = len(next(iter(tcell.values())))
            else:
                N = int(skip or 0)
            if N <= 0:
                continue
            for prop in list(cell.keys()):
                arr = cell[prop]
                if hasattr(arr, "__len__") and not isinstance(arr, (str, bytes)) and len(arr) > N:
                    cell[prop] = _np.asarray(arr)[N:]
            dropped[int(temp)] = dropped.get(int(temp), 0) + N
    if dropped:
        print("[figs] figure-time hold-out: dropped leading frames per temp "
              + ", ".join(f"{T}:{n}" for T, n in sorted(dropped.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", required=True, help="a run's generation_and_backmapping/ dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", default="0,42,123", help="comma-separated seeds present as idpanneal_<seed>.pkl")
    ap.add_argument("--validation-dir", default=None,
                    help="the framework's validation/ dir (has helpers.py, figures/). "
                         "Defaults to this script's own dir if it sits in validation/.")
    ap.add_argument("--first-resid", type=int, default=1)
    ap.add_argument("--resid-range", default=None, help="e.g. 320-333 (optional sub-region)")
    ap.add_argument("--out-dir", default=None, help="default: <gen-dir>/validation_figs")
    ap.add_argument("--validation-pkl", default="validation.pkl",
                    help="validation pickle filename under --gen-dir (e.g. validation.full.pkl)")
    ap.add_argument("--val-hold-out-training", action="store_true",
                    help="at figure time, drop each validation cell's leading training-window "
                         "frames (= len of the matching training.pkl cell) so the comparison uses "
                         "only held-out frames. No rebuild; needs a full-overlap validation.pkl.")
    ap.add_argument("--val-skip-frames", type=int, default=None,
                    help="at figure time, drop this many leading frames from every validation cell "
                         "(manual alternative to --val-hold-out-training).")
    ap.add_argument("--no-training", action="store_true",
                    help="omit the Training MD method from the Rg and secondary-structure "
                         "figures (compare only Validation MD vs IDPAnneal); no rebuild needed")
    a = ap.parse_args()

    vdir = a.validation_dir or os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, vdir)
    sys.path.insert(0, os.path.join(vdir, "figures"))
    import helpers as H

    GEN = os.path.abspath(a.gen_dir)
    LABEL = a.label
    SEEDS = tuple(int(s) for s in a.seeds.replace(" ", "").split(",") if s != "")
    out = a.out_dir or os.path.join(GEN, "validation_figs")
    os.makedirs(out, exist_ok=True)
    RR = None
    if a.resid_range:
        lo, hi = a.resid_range.split("-"); RR = (int(lo), int(hi))

    raw = H.load_run_dir(GEN, seeds=SEEDS, validation=a.validation_pkl)
    training, validation, idp = raw
    if validation is not None and (a.val_hold_out_training or a.val_skip_frames):
        _trim_validation(training, validation,
                         hold_out=a.val_hold_out_training, skip=a.val_skip_frames)
    raw = (training, validation, idp)
    md_temps  = sorted(training.keys())
    gen_temps = sorted(idp[0].keys())
    overlap   = [t for t in md_temps if all(t in s for s in idp)]
    ds = [training] + ([validation] if validation is not None else []) + list(idp)
    temps = H.common_temps(*ds)
    states = H.all_states(*ds)
    print(f"[figs] MD temps {md_temps}")
    print(f"[figs] generated temps {gen_temps}")
    print(f"[figs] overlap (paired comparison) {overlap}")
    print(f"[figs] validation={'present' if validation is not None else 'absent'}  seeds={SEEDS}  states={len(states)}")
    if sorted(overlap) != md_temps:
        print("[figs] NOTE: generated temps do not cover every MD temp -> the paired panels "
              "(Rg vs temperature, FES grid) need sample_temperatures to include the MD temps; "
              "re-sample at the MD temps (plus any interpolated) for the full comparison.")
    if not overlap:
        print("[figs] WARNING: no overlap between MD and generated temps; paired panels will be skipped.")
    T0 = (overlap or temps or gen_temps)[0]

    if a.no_training:
        print("[figs] --no-training: Training MD omitted from the Rg and secondary-structure figures; "
              "the SPIB landscape and state panels include the MD reference by construction.")

    def do(name, fn):
        try:
            fn(); print(f"[figs] wrote {name}")
        except Exception as e:
            print(f"[figs] SKIP {name}: {type(e).__name__}: {e}")

    def group(name, fn):
        try:
            fn()
        except Exception as e:
            print(f"[figs] SKIP {name} group: {type(e).__name__}: {e}")

    # --- SPIB landscape at an overlap temperature + per-temp grid ---
    def spib_group():
        from fig_spib import figure_spib, figure_fes_grid
        do("spib.png",     lambda: figure_spib(GEN, LABEL, fes_temp=T0, seeds=SEEDS, data=raw,
                                               out=os.path.join(out, "spib.png")))
        do("fes_grid.png", lambda: figure_fes_grid(GEN, LABEL, seeds=SEEDS, data=raw,
                                                   temps=overlap or None,
                                                   out=os.path.join(out, "fes_grid.png")))
    group("spib", spib_group)

    # --- radius of gyration ---
    def rg_group():
        from fig_rg import load_rg, figure_rg_md, figure_rg_interp, figure_rg_dist, figure_rg_dist_kld
        rg = load_rg(GEN, seeds=SEEDS, data=raw)
        if a.no_training:
            rg["stats"].pop("Training MD", None)
            for _T in rg["hists"]: rg["hists"][_T].pop("Training MD", None)
        print(f"[figs] rg: MD temps {rg.get('train_temps')}  generated-only {rg.get('ood_temps')}")
        do("rg_vs_temp.png", lambda: figure_rg_md(GEN, LABEL, reduced=rg, out=os.path.join(out, "rg_vs_temp.png")))
        do("rg_interp.png",  lambda: figure_rg_interp(GEN, LABEL, reduced=rg, out=os.path.join(out, "rg_interp.png")))
        if validation is not None:
            do("rg_dist_kld.png", lambda: figure_rg_dist_kld(GEN, LABEL, reduced=rg, out=os.path.join(out, "rg_dist_kld.png")))
        else:
            do("rg_dist.png", lambda: figure_rg_dist(GEN, LABEL, reduced=rg, out=os.path.join(out, "rg_dist.png")))
    group("rg", rg_group)

    # --- secondary structure (uses the MD/generated overlap) ---
    def ss_group():
        from fig_dssp import load_ss, figure_ss_profile, figure_ss_parity, figure_ss_mean_parity
        ss = load_ss(GEN, seeds=SEEDS, data=raw)
        if a.no_training:
            ss["methods"] = [m for m in ss["methods"] if m != "Training MD"]
            for _T in ss["profiles"]: ss["profiles"][_T].pop("Training MD", None)
        ssref = "Validation MD" if (a.no_training and validation is not None) else None
        print(f"[figs] ss: {ss.get('n_residues')} residues at temps {ss.get('temps')}")
        do("ss_profile.png",     lambda: figure_ss_profile(GEN, LABEL, temp=T0, reduced=ss,
                                                            first_resid=a.first_resid, resid_range=RR, out=os.path.join(out, "ss_profile.png")))
        do("ss_parity.png",      lambda: figure_ss_parity(GEN, LABEL, reduced=ss, reference=ssref, first_resid=a.first_resid, resid_range=RR, out=os.path.join(out, "ss_parity.png")))
        do("ss_mean_parity.png", lambda: figure_ss_mean_parity(GEN, LABEL, reduced=ss, reference=ssref, first_resid=a.first_resid, resid_range=RR, out=os.path.join(out, "ss_mean_parity.png")))
    group("ss", ss_group)

    # --- SPIB state populations over the generated temperatures ---
    def states_group():
        from fig_states import load_states, figure_state_heatmap, figure_state_panel
        S = load_states(GEN, seeds=SEEDS, data=raw)
        print(f"[figs] states kept: {S.get('keep')}")
        do("state_heatmap.png", lambda: figure_state_heatmap(GEN, LABEL, summary=S, out=os.path.join(out, "state_heatmap.png")))
        do("state_panel.png",   lambda: figure_state_panel(GEN, LABEL, summary=S, temp=gen_temps[0], out=os.path.join(out, "state_panel.png")))
    group("states", states_group)

    print(f"[figs] done -> {out}")


if __name__ == "__main__":
    main()
