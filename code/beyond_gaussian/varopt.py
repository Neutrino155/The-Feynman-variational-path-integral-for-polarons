"""Minimise the augmentation bound (varfree.py) over the anharmonic two-body trial at the response grid points.
usage: python varopt.py  -> results/varopt_<alpha>_<beta>.json (parallel over points)"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
POINTS = [(1, 1), (1, 2), (1, 5), (3, 1), (3, 2), (3, 5), (5, 1), (5, 2), (5, 5), (5.25, 20), (6.5, 20)]


def unpack(x, M0, w0):
    x = np.array(x, float); x[2] = min(x[2], np.log(20.0)); x[3] = np.clip(x[3], np.log(0.05), np.log(3.0))
    M = M0 * np.exp(x[0]); k = M / (1 + M) * (np.exp(x[1]) * 1.0)
    b = np.exp(x[2]); a = b * np.exp(x[3]); k0 = M * (w0 * np.exp(x[4])) ** 2
    return M, k, a, b, k0


def job(ab):
    from pvpi import continuum as C
    import varfree as VF
    alpha, beta = ab
    t0 = time.time()
    v, w, F_os = C.solve(beta, [(alpha, 1.0)])
    M0 = (v * v - w * w) / (w * w)
    # x[1] = ln(v_eff^2) for the spring k = mu v_eff^2
    f = lambda x: VF.bound(*unpack(x, M0, w), beta, alpha) if x[1] > 2 * np.log(0.5 * v) else 1e3
    best = None
    for start in ([0, 2 * np.log(v), np.log(0.05), 0.0, 0.0], [0, 2 * np.log(v), np.log(0.3), np.log(0.3), 0.0],
                  [0, 2 * np.log(1.3 * v), np.log(1.0), np.log(0.1), 0.0]):
        try:
            r = minimize(f, start, method="Nelder-Mead", options=dict(maxfev=600, xatol=1e-4, fatol=1e-6))
        except Exception as e:
            continue
        if best is None or r.fun < best.fun:
            best = r
    M, k, a, b, k0 = unpack(best.x, M0, w)
    out = dict(alpha=alpha, beta=beta, F_osaka=float(F_os), F_var=float(best.fun), params=dict(M=M, k=k, a=a, b=b, k0=k0),
               v=float(v), w=float(w), nfev=int(best.nfev), seconds=time.time() - t0)
    json.dump(out, open(os.path.join(HERE, "results", f"varopt_{alpha:g}_{beta:g}.json"), "w"), indent=1)
    print(f"{alpha:g} {beta:g}: Osaka {F_os:.5f}  two-body {best.fun:.5f}  gain {F_os - best.fun:.5f}  {out['params']}  {out['seconds']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    pts = POINTS if len(sys.argv) < 2 else [tuple(map(float, p.split(","))) for p in sys.argv[1:]]
    with Pool(len(pts)) as P:
        P.map(job, pts)
