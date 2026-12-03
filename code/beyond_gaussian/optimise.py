"""Optimise non-Gaussian drifts for the Frohlich polaron at T = 0 with common random numbers.
usage: python optimise.py GPU ALPHA KIND   -> results/opt_<kind>_<alpha>.json"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from sde_bound import energy_jit
alpha = float(sys.argv[2]); kind = sys.argv[3]
DT = float(os.environ.get("BG_DT", "0.01")); NW, NSEG = 16384, 4
TAG = os.environ.get("BG_TAG", "")
KEY = jax.random.PRNGKey(1234)


def feynman(alpha):
    from pvpi import continuum as C
    v, w, E = C.solve(np.inf, [(alpha, 1.0)])
    return v, w, E


v, wF, EF = feynman(alpha)


def unpack(x):
    if kind == "linear":
        return dict(kappa=np.exp(x[0]), w=np.exp(x[1]), D=0.0)
    if kind == "rational":
        return dict(kappa=np.exp(x[0]), w=np.exp(x[1]), a=np.exp(x[2]), b=np.exp(x[3]), D=0.0)
    if kind == "rbf":
        return dict(kinf=np.exp(x[0]), w=np.exp(x[1]), c=np.array(x[2:7]), D=0.0)


def x0s():
    k, w = v - wF, wF
    if kind == "linear":
        return [np.log([k, w])]
    if kind == "rational":
        return [np.log([k, w, 1.0, 1.0]), np.log([k * 1.5, w, 0.3, 1.0]), np.log([k * 2, w, 0.1, 1.0])]
    if kind == "rbf":
        return [np.r_[np.log([k, w]), np.zeros(5)], np.r_[np.log([k * 0.7, w]), [0, 0, 1.0, 0.5, 0]]]


def E(x, nw=NW, dt=DT, key=KEY, nseg=NSEG):
    p = {k_: jnp.asarray(v_) for k_, v_ in unpack(x).items()}
    e, se, c, a = energy_jit(p, kind, alpha, key, nw=nw, dt=dt, nseg=nseg)
    return float(e), float(se)


t0 = time.time(); best = None
for x0 in x0s():
    r = minimize(lambda x: E(x)[0], x0, method="Nelder-Mead",
                 options=dict(maxfev=250 if kind != "rbf" else 600, xatol=1e-3, fatol=2e-5))
    if best is None or r.fun < best.fun:
        best = r
    print(kind, alpha, "start done", r.fun, time.time() - t0, flush=True)
# precise evaluation at three time steps with fresh random numbers
evals = {}
for dt in ((0.01, 0.005, 0.0025) if DT >= 0.005 else (DT, DT / 2)):
    evals[str(dt)] = E(best.x, nw=65536, dt=dt, key=jax.random.PRNGKey(99), nseg=8)
lin = dict(kappa=v - wF, w=wF, D=0.0)
os.makedirs("results", exist_ok=True)
json.dump(dict(alpha=alpha, kind=kind, x=list(best.x), params={k_: (np.asarray(v_).tolist()) for k_, v_ in unpack(best.x).items()},
               E_opt_crn=best.fun, evals=evals, feynman=dict(v=v, w=wF, E=EF), seconds=time.time() - t0),
          open(f"results/opt_{kind}_{alpha:g}{TAG}.json", "w"), indent=1)
print("done", kind, alpha, evals, "Feynman", EF, flush=True)
