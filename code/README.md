# Code for the variational path-integral polaron papers

Scripts used to compute the data and draw the figures for

- the Letter (PRL) and its Supplemental Material,
- the companion paper (PRB),
- the long review ("The Feynman variational path integral for polarons").

Python 3 with numpy, scipy and matplotlib. Units throughout are hbar = k_B = 1 and omega_0 (or omega_H) = 1 unless a script says otherwise.

## Workflow (start here)

Everything runs through one driver:

```
python workflow.py list                    # every target, the figures it writes, rough cost
python workflow.py run benchmarks          # dense sweeps with exact comparisons (uses all cores)
python workflow.py run bench_lattice       # a single target
python workflow.py run revision            # figures added in the December 2026 revision
python workflow.py run legacy              # original figure scripts (plots from saved data)
python workflow.py run peierls --compute   # also rerun a legacy target's compute scripts first
python workflow.py check                   # print stored diagnostics
```

Options: `--jobs N` (default all cores, or `$PVPI_JOBS`), `--force` to ignore cached results.

* `pvpi/` is the shared library: `continuum` (Feynman/Osaka bound in the F_0, <S_0,int>_0, <S_int>_0 form,
  mass, FHIP mobility by the contour formula and by direct real-time integration), `lattice` (renormalised
  and memory walks, perturbative limits), `exact` (Holstein-ring and Holstein-dimer exact diagonalisation),
  `util` (paths, process-parallel map, parameter-keyed result cache, plotting style).
* `benchmarks/` holds the large sweeps. Each module defines `PARAMS`, `compute()`, `diagnostics()` and
  `plot()`; results are cached in `data/<target>.json` with the parameters, host, date and run time, and
  diagnostics (limits, consistency checks, bound violations, exact-diagonalisation convergence) go to
  `data/diagnostics/<target>.json`. Change `PARAMS` to widen a sweep; the cache invalidates itself.
* The legacy and revision scripts are unchanged in behaviour and run in their own folders, so their
  relative paths keep working; `workflow.py` records which compute scripts feed which figure.

| Target | Paper figures | What it sweeps | Exact or independent comparison |
|---|---|---|---|
| `bench_continuum` | `my_T0.pdf` (Sec. 5.3), `my_mobility.pdf` (Sec. 8.7) | Frohlich T = 0 solution at 300 couplings (alpha <= 15); Osaka/FHIP on a 48 x 36 (alpha, T) grid; mobility at 160 temperatures | DiagMC energies and masses (Hahn et al. 2018, `data/reference/`); fitted weak (-1/81) and strong (-3 ln 2 - 3/4) coupling constants; low-T limit; Bessel-series vs quadrature vs real-time memory function; f-sum rule |
| `bench_lattice` | `lat_ed.pdf` (Sec. 10.8), `lat_energy.pdf` (Sec. 10.7) | 1D Holstein at gamma = 0.5, 1, 2 (16 couplings each); dense 1D (84) and 3D (40) curves at gamma = 1 | exact diagonalisation of 6-, 8- and 10-site rings with cutoff checks; perturbation theory; bound violations |
| `bench_dimer` | `fig_manypolaron_bound.pdf` (Sec. 14.4), Table 14.1 | sampled phonon-side bounds at 31 couplings, beta omega_0 = 4 and 10 (2e5 evaluation paths); deterministic bound at 40 couplings and five temperatures | exact grand potential (phonon cutoff 60 vs 45); statistical violations |

## Layout

```
code/
  continuum_and_lattice/  core library (fva.py, style.py, lat_mu.py, ...): continuum Feynman/FHIP,
                          lattice Holstein bounds, memory walk, exact diagonalisation; review figures
  thornber_lattice/       self-consistent (Thornber) lattice closure (tl.py, dressed.py), benchmarks,
                          comparison plots (coplots.py)
  peierls/                Holstein-Peierls bounds and closure, retarded dressing, atlas (model maps),
                          rubrene (rub3d_run.py, rubqp.py, design.py), most PRB figures; saved data (*.pkl)
  prl/                    Letter figures (figPRL.py), ground-state scan (gs_scan.py); saved data (*.npy)
  pimc/                   continuous-time worldline path sampling (exact benchmark), inference scripts
  exact_1d/               finite-temperature exact diagonalisation
  heom/                   hierarchical equations of motion for the dimer (blip/NIBA check)
  dmft_comparison/        single-polaron DMFT for the 3D Holstein model
  dispersion/             momentum-resolved bounds and dispersions
  realtime/               real-time path sampling tests
  open_problems/          open-problems work merged into the review (Secs. 9.1, 9.3, 10.9, 14.4):
                          energy balance (tf.py, eb.py), phonon-side many-polaron bound (mcb2.py, mcb3.py,
                          ed.py), reversible walks (walks.py, tether2.py), DiagMC comparison;
                          part2/: optimal Gaussian on rotated contours (rot.py, rot2.py), SrTiO3 branches
                          (ebmulti.py, run_sto.py), convexity checks; remaining_problems_note.tex (proofs)
  new_figures/            figures added in the December 2026 revision (see table below); style_new.py
  prl_latex/prl_build/    pieces from which the Letter's main.tex is assembled (assemble.py)
```

**Run each script from its own folder**, e.g. `cd code/peierls && python figAtlas.py map opt stat peierls`. Scripts import sibling modules from their folder and the shared library in `continuum_and_lattice/`. Hard-coded paths have been replaced by `ROOT` (= the `code/` folder), so the bundle can live anywhere; `ROOT+'/../figs/'` is the repository's `figs/` folder, which the review includes directly. Some scripts write figures to `figs/`, others to their own folder; the table gives the output name. Many figure scripts take panel/mode names as arguments (`which = sys.argv[1:]`).

## Status of each figure

"Tested" means the figure was regenerated from this bundle, with the data included here, before packaging. "Regenerate data" means the plotting script is here but its input data are not; run the listed compute script(s) first. Some compute scripts are expensive (minutes to hours).

### Letter (PRL)

| Figure | File | Plotting script | Input data | Status |
|---|---|---|---|---|
| 1 (crystal and lattice model) | TikZ | `prl_latex/prl_build/fig0.tex` | - | in LaTeX |
| 2 (worldline, memory walk) | TikZ | `prl_latex/prl_build/fig1.tex` | - | in LaTeX |
| 3 (benchmarks) | `prl_bench.pdf` | `prl/figPRL.py bench` | `prl/ed1d.npy`, `prl/dense_gs.npy` (from `prl/gs_scan.py`); `peierls/benchRet2.pkl` (from `peierls/master.py`) | tested |
| 4 (transport landscape) | `prl_landscape.pdf` | `prl/figPRL.py land` | `peierls/atlasA.pkl` (from `peierls/atlas.py`) | tested |
| 5 (rubrene) | `prl_rubrene3.pdf` | `prl/figPRL.py rub3` | `peierls/dense_R.pkl` (`peierls/master.py`), `peierls/rubqp.pkl` (`peierls/rubqp.py`), `peierls/design.pkl` (`peierls/design.py`) | tested |

### Supplemental Material

| Figure | File | Plotting script | Input data | Status |
|---|---|---|---|---|
| S1 (imaginary-time displacement vs path sampling) | `coplot_W.pdf` | `thornber_lattice/coplots.py` | path-sampling output `pimc/prod_*` (from `pimc/prod.py`), `thornber_lattice/grid.npy` | regenerate data (path sampling, slow) |
| S2 (rubrene design maps) | `rubrene_design.pdf` | `peierls/figPRX.py design` | `peierls/design.pkl` (`peierls/design.py`) | tested |

Rubrene numbers quoted in the text: `peierls/rub3d_run.py` (3D tensor), `peierls/rubqp.py` (quasiparticle closure, optics), `peierls/rubmm.pkl` (multimode), `peierls/rubE.pkl` (energetics); exact diagonalisation of the chain with `continuum_and_lattice/` ED routines.

### Companion paper (PRB)

| Figure | File | Plotting script | Input data | Status |
|---|---|---|---|---|
| ground states vs ED | `lat_ed.pdf` | `continuum_and_lattice/newfigs.py ed` | `ed1d.npy` (`continuum_and_lattice/ed_run.py`), `memscan1d.npy` (`continuum_and_lattice/memscan.py`) | regenerate data |
| imaginary-time benchmark | `coplot_W.pdf` | `thornber_lattice/coplots.py` | as SM Fig. S1 | regenerate data (slow) |
| comparison with DMFT | `coplot_dmft_mu.pdf` | `peierls/figs_dense.py` | `peierls/dense_*.pkl` (included); DMFT scan `dmft_comparison/mu_scan.npy`, `optics.npy` from `dmft_comparison/dmft.py` | regenerate DMFT data |
| retarded vs static dressing | `figs_ret.pdf` | `peierls/figRet.py` | `peierls/retgrid.pkl` (`peierls/retgrid.py`) | tested |
| multi-bond Peierls bound | `figs_mb.pdf` | `peierls/figMB.py` | `peierls/mb*.pkl` (`peierls/runMB*.py`) | tested |
| closures in 2D | `closures_2d.pdf` | `peierls/figClos_model.py` | computed in the script | tested |
| HEOM dimer | `heom_dimer.pdf` | `heom/hfig.py` | computed (about 1 min) | tested |
| model atlas: statics, maps, optics, Peierls | `atlas_stat.pdf`, `atlas_map.pdf`, `atlas_opt.pdf`, `atlas_peierls.pdf` | `peierls/figAtlas.py stat map opt peierls` | `peierls/atlas*.pkl` (`peierls/atlas.py`, `atlas2.py`, `atlasPE.py`) | tested |

The schematic figures in the PRB (worldline, memory walk, closure scheme, blips) are TikZ inside `prb.tex`.

### Review

The review's figures are drawn by the scripts below. Most of their input data were not kept, so run the compute script first; scripts with no input data compute everything themselves.

| File | Plotting script | Compute script for its data |
|---|---|---|
| `my_T0.pdf`, `my_thermal.pdf`, `my_mobility.pdf`, `my_spectra.pdf`, `my_kernel.pdf` | `continuum_and_lattice/f1.py`, `f2.py`, `f3.py`, `f4.py`, `f8.py` | computed in script (`fva.py`) |
| `my_holstein.pdf` | `continuum_and_lattice/f6new.py` | `f1.py` (`T0.npy`), `f6a.py` (`hol_n*.npy`) |
| `thornber.pdf`, `thornber_feynman.pdf`, `gauss_hierarchy.pdf` | `continuum_and_lattice/fig_adv.py` | `thornber.py`, `tf_run.py`, `optg2.py`, `multiN.py`, `multiN3.py` |
| `bipolaron.pdf`, `moment_bound.pdf`, `niba.pdf`, `trial_paths.pdf` | `continuum_and_lattice/fig_new2.py` | `bipscan.py` |
| `cond_map.pdf`, `mob_planck.pdf`, `specN.pdf`, `thermal_maps.pdf` | `continuum_and_lattice/fig_repl.py` | `condmap.py`/`condmap2.py`, `mobplanck.py`, `specN.py`, `thermgrid.py`/`thermgrid2.py` |
| `lat_ed.pdf`, `lat_params.pdf`, `lat_mc.pdf`, `landscape.pdf`, `thermmass.pdf`, `dsg_check.pdf`, `multiN2.pdf` | `continuum_and_lattice/newfigs.py ed params mc land mass dsg multiN` | `ed_run.py`, `memscan.py`, `mc_mem.py`, `land.py`, `fmass.py`, `multiN.py` |
| `lat_energy.pdf` | `continuum_and_lattice/flat.py` | `lat_n1.npy` (lattice bound scan in `continuum_and_lattice/`) |
| `lat_mobility.pdf` | `continuum_and_lattice/flat2.py` | computed in script (`lat_mu.py`) |
| `manypolaron.pdf` | `continuum_and_lattice/manyfig.py` | computed in script (`manypol.py`) |
| `dispersions.pdf` | `dispersion/dispfig.py` | `continuum_and_lattice/edK.py` (`edK_*.npy`), `dispersion/frohK.py` |
| `closure_spectra.pdf`, `closure_mobility_map.pdf` | `thornber_lattice/gridfigs.py` | `thornber_lattice/grid.py` (`grid.npy` included) |
| `ring_dynamics.pdf` | `thornber_lattice/ringdyn.py` | `thornber_lattice/ringcmp.py` |
| `coplot_W.pdf`, `coplot_limits.pdf` | `thornber_lattice/coplots.py` | `pimc/prod.py`, `thornber_lattice/bench4.py`, `vs_dmft.py` |
| `heom_dimer.pdf` | `heom/hfig.py` | computed in script |
| `figs_gsP.pdf`, `figs_specP.pdf`, `figs_mobP.pdf` | `peierls/figsP.py` | `peierls/gsP.pkl`, `gridP.pkl` (included; `gridP.py`) |
| `figs_wP.pdf` | `peierls/figW.py` | `peierls/wP.pkl` (included; `runW.py`) |
| `figs_mb.pdf`, `figs_ret.pdf`, `figs_rubqp.pdf` | `peierls/figMB.py`, `figRet.py`, `figRubQP.py` | included `*.pkl` |

## Building the Letter's main.tex

`prl_latex/prl_build/assemble.py` builds `prl.tex` from `pre.tex` (preamble), `body.tex` (text), `fig0.tex`/`fig1.tex` (TikZ figures), `figs.tex` (figure blocks) and `bib_full.tex` (bibliography, pruned to cited keys). The Overleaf project already contains the assembled file as `main.tex`; edit that directly unless you prefer to work from the pieces. The PRB and the review are edited directly as `.tex` files.

## Not included

Raw path-sampling samples and the DMFT scans were not kept; the scripts that produce them are included. Exploratory and debugging scripts (for example `pimc/dbg*.py`) are kept for completeness but are not needed for any figure.

### Review: figures from the open-problems work and the December 2026 revision

All run from their own folder; outputs go to the repository `figs/` folder unless stated.

| File (in `figs/`) | Section | Script | Data / notes |
|---|---|---|---|
| `fig_energy_balance.pdf` | 9.3 | `open_problems/figs.py` (writes to its own folder) | `open_problems/eb.json` from `eb.py`; `eb_reopt.json` from `eb_reopt.py` (table) |
| `sto_breakdown.pdf` | 9.3 | `new_figures/fig_sto_breakdown.py` | `open_problems/part2/sto_300.json` from `part2/run_sto.py 300` |
| `optgauss_diagmc.pdf` | 9.1 | `open_problems/part2/compare2.py` (writes `fig_optgauss_diagmc.pdf` in its folder) | `spec_*.json` (`../runspec.py`), `rot_*.json` (`rot.py`, `rot2.py`), DiagMC digitised in `dmc_defilippis2006.npz` / `../dmc_defilippis2006_digitised.csv` (`../extract.py`, `../parse.py`) |
| `fig_manypolaron_bound.pdf` | 14.4 | `new_figures/fig_dimer_bound.py` | sampled bounds in `new_figures/dimer_bound_beta4.csv` (from `open_problems/mcb2.py`, `mcb3.py`); exact from `open_problems/ed.py`; deterministic 1D bound computed in the script (same functional as `part2/mfdimer.py`) |
| `walk_spectra.pdf` | 10.9 | `new_figures/fig_walk_spectra.py` | optimises the memory and reversible walks with `open_problems/walks.py`, `tether2.py` (about 2 min; cached in `walk_params.json`) |
| `anisotropy.pdf` | 5.8 | `new_figures/fig_anisotropy.py` | computed in the script (cached in `anisotropy.json`) |
| `materials_mobility.pdf` | 17.1 | `new_figures/fig_materials_mobility.py` | computed in the script (cached in `materials_mobility.json`); experimental values quoted in the script header with sources |

The schematics added in the revision (roadmap, energy flow, reversible-walk states, mirror-image construction) are TikZ in the `.tex` files. Delete the `*.json` caches in `new_figures/` to recompute from scratch.
