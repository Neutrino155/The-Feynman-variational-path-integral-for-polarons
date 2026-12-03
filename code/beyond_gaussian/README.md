# Beyond the Gaussian class: controlled-diffusion trials (Sec. 16.5)

Rigorous (up to statistical error) variational bounds for the 3D Frohlich polaron at T = 0 with a
non-Gaussian trial path measure: the electron diffuses with a learned nonlinear restoring force towards a
memory coordinate that follows it, `dr = f(r - X) dt + dW`, `dX = w (r - X) dt`. By Girsanov the cost is
`E|f|^2/2` per unit time; the bound is evaluated by simulation in JAX (GPU), with a pathwise control variate
for the attraction. A linear force reproduces Feynman's bound exactly.

Requires the `jax` conda environment (JAX with CUDA). Steps:

```
python optimise.py GPU ALPHA KIND            # KIND = linear | rational | rbf;  BG_DT=0.001 BG_TAG=_dt001 for strong coupling
python final_eval.py GPU ALPHA               # best run vs Feynman on common random numbers, dt -> 0 extrapolation
python fig_beyond_gaussian.py                # figs/beyond_gaussian.pdf
```
`run_all.sh` and `run_final.sh` run alpha = 3, 5, 7, 9, 12 on three GPUs. Results are in `results/`
(`final_<alpha>.json`: energies per time step, extrapolated gain, optimised parameters).

| alpha | gain over Feynman (dt -> 0) | non-Gaussian bound | DiagMC |
|---|---|---|---|
| 3 | 0.018 | -3.151 | -3.168 |
| 5 | 0.043 | -5.483 | -5.553 |
| 7 | 0.069 | -8.182 | -8.310 |
| 9 | 0.097 | -11.583 | -11.725 |
| 12 | 0.14 | -18.28 | -18.594 |

Caution: optimising at a large time step lets the optimiser exploit the discretisation error (alpha >= 9 at
dt = 0.01); always optimise at dt <= 0.001 at strong coupling and check the gain is stable as dt -> 0.
