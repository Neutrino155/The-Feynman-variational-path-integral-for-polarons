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

## Guided SMC, an amortised correction, finite T and response (Sec. 16.6)

The trial is used as a proposal for sequential Monte Carlo (Girsanov weights, resampling, ln Z estimator with a
short-time correction), which converges to the exact energy / free energy. Bootstrapping regresses the drift on
the resampled paths. Training data then fit two small models so that inference needs no sampling.

```
smc.py, bootstrap.py           T = 0 guided SMC; drift regression (bootstrap.py GPU ALPHA: Feynman -> learned guide)
amortised/datagen.py GPU A     one training point: optimal Gaussian + SMC with the drift model's guide + 2 refits
amortised/chain.sh GPU A...    a chain of training points; refits both models after each (fit_models.py)
amortised/models.py            DriftModel (guide coefficients vs ln alpha) and CorrectionModel (4 numbers):
                               dE = -a^2 [G + (p0 + p1 a)/(1 + p2 a + p3^2 a^3)],  G = 0.108513 - 1/(3 pi)
                               points with ESS < 5% are rejected (weight degeneracy biases ln Z upwards)
smc_bridge.py                  finite-T guided Brownian-bridge SMC: F_pol and imaginary-time MSD W(tau)
ftgrid.py GPU ALPHAS           F(alpha, beta) grid -> amortised/data/ft_*.json;  amortised/fit_finiteT.py (9 numbers)
twobody.py                     anharmonic two-body trial: eigenstates, W(tau), closed-form FHIP Gamma(Omega)
response.py GPU A B            exact W(tau) by bridge SMC + tiers 1-3 (anharmonic FHIP, Thornber closure, max-ent)
retier.py results/*.json       re-run tiers 2-3 (adaptive Thornber damping) on saved exact data
amortised/cost.py              training / inference timings and DiagMC comparison -> amortised/data/cost.json
diagmc/diagmc.cpp              minimal DiagMC for the cost comparison (g++ -O3 -fopenmp; ./diagmc alpha mu tmin tmax s threads)
fig_amortised.py               figs/nongauss_amortised.pdf, figs/nongauss_response.pdf
varfree.py                     rigorous finite-T bound for the reversible anharmonic two-body trial (augmentation bound)
varopt.py [a,b ...]            minimise it at the response grid (CPU, parallel) -> results/varopt_*.json
charfn.py GPU A B              exact density correlator Phi(q, tau) by bridge SMC (run_charfn.sh)
varresp.py                     sigma, mu of the variational trial; W(tau) and Phi checks -> results/varresp_*.json
fwdfit.py                      forward-KL fit of the same family to Phi and W -> results/fwdfit_*.json
selfcons.py                    projected Thornber condition within the family -> results/selfcons_*.json
fig_varresp.py                 figs/nongauss_varresp.pdf
jchain.py                      Jacobi chains of (an)harmonic fictitious particles: bound, exact contour mobility, closed-form sigma
chainopt.py [FAM | FAM:a,b]    optimise families N1 / A (two anharmonic) / B (anharmonic + 3 harmonic cloud modes)
chainresp.py [FAM ...]         mobility, W(tau), correlator and Thornber-consistency checks -> results/chainresp_*.json
fig_families.py                figs/nongauss_families.pdf
```
Numerical traps found while optimising chains (all guarded in jchain.py / chainopt.py): soft modes outside the
truncated basis (TRK sum rule < 0.995 rejected), grid error in large zero-point energies (anharmonic ln Z referred to
the harmonic reference on the same grid), reference springs the grid cannot resolve, unbounded fictitious masses
(cap M <= 200; one optimum sits on the cap and its mobility is cap-dependent).

Results (L4 GPUs, Xeon Silver 4410Y): the 4-number correction trained on alpha = 1-10 (1.8 GPU-h) matches
DiagMC (Hahn et al. 2018) to 0.016 (0.13%) for alpha <= 10 and to 0.5% when extrapolated to alpha = 15;
inference costs 3 us on top of the Gaussian solve. One SMC energy to 1e-3 costs ~20 GPU-s at alpha = 5 but
rises steeply past alpha ~ 8 (falling ESS). Response: exact W(tau) does not fix the DC mobility
(max-ent reconstructions with different priors fit W to 0.3% and differ by 45% in mu); Thornber's closure fails
to converge at alpha = 5, beta = 5 and at beta = 20.
