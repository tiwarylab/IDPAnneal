# figures

Each module reads the pickles once, computes the summaries its figures
need -- per-temperature means, histograms, per-residue or per-state
statistics -- and draws from those. Pass the result back in (`reduced=`,
`summary=`, `data=`) so several figures share one read.

| Function | Draws |
|----------|-------|
| `fig_spib.figure_spib` | the SPIB landscape per ensemble -- free energy, state projection, population profile -- beside the state-population parity on a broken axis |
| `fig_spib.figure_fes_grid` | free energy at every temperature: ensembles down, temperature across |
| `fig_rg.figure_rg_md` | mean Rg against temperature, model and MD, at the temperatures the MD ran |
| `fig_rg.figure_rg_interp` | the same across every generated temperature, open markers where no MD exists |
| `fig_rg.figure_rg_dist_kld` | P(Rg) per temperature, above the KL divergence computed from those histograms |
| `fig_dssp.figure_ss_profile` | helix, coil and beta fraction at every residue, one panel per class |
| `fig_dssp.figure_ss_parity` | model against reference fraction, one point per residue per temperature |
| `fig_dssp.figure_ss_mean_parity` | the same averaged over a residue range, one point per temperature with error bars |
| `fig_states.figure_state_heatmap` | state populations, states by temperature, on a logit colour scale |
| `fig_states.figure_state_panel` | one temperature taken apart: each state's population, Rg, and secondary structure |

## Arguments worth knowing

`fes_temp` must name a temperature the MD ran; the error lists what is
available rather than quietly using a neighbour.

`axis_range` in `figure_spib` places the parity panel's broken axis as
`((low_lo, low_hi), (high_lo, high_hi))` in percent. A point inside the
gap is not drawn -- `report_axis_break` says how many, and is meant to be
run by hand when choosing the range for a new system.

`resid_range` in `fig_dssp` is given in residue NUMBERS, with
`first_resid` naming the first residue in the pickles. A fragment
numbered from 306 takes `(320, 333)`, not `(14, 27)`.

`limits` fixes the latent axes; without it they come from the data. The
free energy is binned on whatever limits are in force, so a landscape
always has its full resolution inside the panel.

## Errors

Error bars are SEM over replicas: trajectories for the MD, seeds for
IDPAnneal. They measure how much the answer moves between independent
runs, which is not the same as how well any one run has converged.
