"""Training data for the amortised non-Gaussian correction (T = 0 Frohlich polaron).
For one alpha: optimal Gaussian energy (deterministic), then guided SMC with a short bootstrap
(guide -> SMC -> drift regression -> SMC) starting from the drift predicted by the current amortised
drift model (or Feynman's spring if none). Writes data/point_<alpha>.json.
usage: python datagen.py GPU ALPHA [N_ITER]"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "continuum_and_lattice"))
import numpy as np, jax, jax.numpy as jnp
from smc import run, estimates, regression_data, fit_force
from pvpi import continuum as C
from optg2 import solve_opt

alpha = float(sys.argv[2]); NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 2
t0 = time.time()
v, wF, EF = C.solve(np.inf, [(alpha, 1.0)])
_, EG, *_ = solve_opt(alpha, verbose=False)
scale = np.sqrt(3.42 / v); s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]) * scale
guide_src = "feynman"; c = np.array([v - wF, 0, 0, 0, 0, 0.0]); w = wF
mfile = os.path.join(HERE, "data", "drift_model.json")
if os.path.exists(mfile):
    sys.path.insert(0, HERE)
    from models import DriftModel
    c, w = DriftModel.load(mfile).predict(alpha, v, wF); guide_src = "amortised"
DT = 0.005 if alpha <= 7 else 0.0025
N = 16384; R = int(0.5 / DT); NB = 100; BURN = 25
hist = []
for it in range(NIT + 1):
    lnm, dsum, ess, hr, hX, tt = run(jax.random.PRNGKey(int(1000 * alpha) + it), jnp.asarray(c, jnp.float32),
                                     jnp.asarray(s, jnp.float32), float(w), alpha, N=N, dt=DT, win=10.0, R=R, nblocks=NB)
    (Es, es), _ = estimates(lnm, dsum, R, DT, BURN, alpha)
    ESS = float(np.mean(np.asarray(ess[BURN:])))
    hist.append(dict(iter=it, c=list(map(float, c)), w=float(w), E_smc=float(Es), se=float(es), ESS=ESS))
    print(f"alpha={alpha} it={it} guide={guide_src if it == 0 else 'refit'}: E={Es:.4f}+-{es:.4f} ESS={ESS:.3f}", flush=True)
    if it < NIT:
        rho, dr = regression_data(hr, hX, tt, DT, 2.0, 9.0, stride=3)
        cn = fit_force(rho, dr, s, DT)
        # damped update, and keep the restoring force non-negative (an unstable guide would not be a valid proposal)
        mix = 0.5 if ESS < 0.3 else 1.0
        cn = mix * cn + (1 - mix) * np.asarray(c)
        rr = np.linspace(1e-3, 4 * s[-1], 400)
        B = np.c_[rr, rr[:, None] * np.exp(-rr[:, None] ** 2 / (2 * s ** 2))]
        c = cn if np.all(B @ cn >= 0) and np.all(np.isfinite(cn)) else np.asarray(c)
best = min(hist, key=lambda h: h["se"])
os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
json.dump(dict(alpha=alpha, E_feynman=EF, E_optgauss=float(EG), v=v, w=wF, s=s.tolist(), dt=DT,
               E_smc=best["E_smc"], se_smc=best["se"], ESS_first=hist[0]["ESS"], ESS_last=hist[-1]["ESS"],
               guide=guide_src, c_final=hist[-1]["c"], w_final=hist[-1]["w"], history=hist, seconds=time.time() - t0),
          open(os.path.join(HERE, "data", f"point_{alpha:g}.json"), "w"), indent=1)
