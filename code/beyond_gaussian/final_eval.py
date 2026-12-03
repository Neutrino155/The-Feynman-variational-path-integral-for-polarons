"""Precise comparison of the best non-Gaussian drift with Feynman's (linear) trial at the same random numbers,
for a sequence of time steps; the gain is extrapolated to dt -> 0 and added to Feynman's exact bound.
usage: python final_eval.py GPU ALPHA  -> results/final_<alpha>.json"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from sde_bound import energy_jit
alpha = float(sys.argv[2])
import glob
R = [json.load(open(f)) for f in glob.glob(f"results/opt_*_{alpha:g}*.json") if "linear" not in f]
smallest = lambda d: d["evals"][min(d["evals"], key=float)]   # energy at the smallest evaluated time step
best = min(R, key=lambda d: (float(min(d["evals"], key=float)), smallest(d)[0]))
F = best["feynman"]
lin = dict(kappa=F["v"] - F["w"], w=F["w"], D=0.0)
pb = {k: jnp.asarray(np.array(v)) for k, v in best["params"].items()}
pl = {k: jnp.asarray(v) for k, v in lin.items()}
dts = [0.004, 0.002, 0.001, 0.0005] if alpha >= 7 else [0.008, 0.004, 0.002, 0.001]
out = []
for dt in dts:
    key = jax.random.PRNGKey(2026)
    t = time.time()
    el = energy_jit(pl, "linear", alpha, key, nw=32768, dt=dt, nseg=6)
    en = energy_jit(pb, best["kind"], alpha, key, nw=32768, dt=dt, nseg=6)
    out.append(dict(dt=dt, E_lin=float(el[0]), se_lin=float(el[1]), E_nl=float(en[0]), se_nl=float(en[1])))
    print(alpha, dt, out[-1], round(time.time() - t, 1), flush=True)
dt = np.array([o["dt"] for o in out]); gain = np.array([o["E_nl"] - o["E_lin"] for o in out])
A = np.c_[np.ones_like(dt), np.sqrt(dt), dt]
c = np.linalg.lstsq(A, gain, rcond=None)[0]
c2 = np.polyfit(dt[-3:], gain[-3:], 1)                # linear-in-dt fit of the three smallest steps
lin_ext = np.linalg.lstsq(A, np.array([o["E_lin"] for o in out]), rcond=None)[0]
res = dict(alpha=alpha, kind=best["kind"], params=best["params"], feynman=F, runs=out,
           gain_extrap_sqrt=float(c[0]), gain_extrap_lin=float(c2[1]), E_lin_extrap=float(lin_ext[0]),
           E_nonGaussian=float(F["E"] + c[0]))
json.dump(res, open(f"results/final_{alpha:g}.json", "w"), indent=1)
print("RESULT", alpha, best["kind"], "Feynman", F["E"], "gain(dt->0)", c[0], c2[1], "linear extrap", lin_ext[0], flush=True)
