"""Minimise the Jacobi-chain bound (jchain.py) for three reversible families at the response grid points:
  N1  one anharmonic mode (= twobody), re-evaluated with the same numerics as the others
  A   two anharmonic modes
  B   one anharmonic mode + 3 harmonic 'cloud' modes
usage: python chainopt.py [FAMILY ...]  -> results/chain_<FAM>_<alpha>_<beta>.json  (CPU, one process per job)"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
POINTS = [(1, 1), (1, 2), (1, 5), (3, 1), (3, 2), (3, 5), (5, 1), (5, 2), (5, 5), (5.25, 20), (6.5, 20)]


def anh(x):
    """x = ln M, ln k, ln b, ln(a/b) (clipped)"""
    M, k = np.exp(x[0]), np.exp(x[1]); b = np.exp(min(x[2], np.log(20.0))); a = b * np.exp(np.clip(x[3], np.log(0.05), np.log(3.0)))
    return (M, k, a, b)


def build(fam, x):
    if fam == "N1":
        return [anh(x[:4])], [np.exp(x[4])]
    if fam == "A":
        return [anh(x[:4]), anh(x[4:8])], [np.exp(x[8]), np.exp(x[9])]
    if fam == "B":
        h = [(np.exp(x[5 + 2 * j]), np.exp(x[6 + 2 * j]), 0.0, 0.0) for j in range(3)]
        return [anh(x[:4])] + h, [np.exp(x[4])] + [m[1] for m in h]


def job(arg):
    fam, (alpha, beta) = arg
    import jchain as J
    t0 = time.time()
    V = json.load(open(os.path.join(HERE, "results", f"varopt_{alpha:g}_{beta:g}.json")))
    p = V["params"]
    x1 = [np.log(p["M"]), np.log(p["k"]), np.log(max(p["b"], 1e-3)), np.log(max(p["a"], 1e-3) / max(p["b"], 1e-3)), np.log(p["k0"])]
    if fam == "N1":
        starts = [np.array(x1)]
    elif fam == "A":
        starts = [np.array(x1[:4] + [np.log(0.3 * p["M"]), np.log(p["k"]), np.log(0.1), 0.0] + [x1[4], np.log(p["k"])]),
                  np.array(x1[:4] + [np.log(3 * p["M"]), np.log(0.3 * p["k"]), np.log(0.1), 0.0] + [x1[4], np.log(0.3 * p["k"])])]
    else:
        starts = [np.array(x1 + sum([[np.log(0.3 * p["M"]), np.log(f * p["k"])] for f in (0.1, 0.4, 1.5)], []))]

    prev = os.path.join(HERE, "results", f"chain_{fam}_{alpha:g}_{beta:g}.json")
    if os.path.exists(prev):
        starts = [np.array(json.load(open(prev))["x"])] + starts

    def f(x):
        try:
            modes, k0 = build(fam, x)
            if any(m[0] < 0.02 or m[0] > 200 or m[1] < 1e-3 for m in modes):
                return 1e3
            ch = J.Chain(modes, k0, beta)
            if min(m.trk() for m in ch.modes) < 0.995:          # basis no longer complete: reject (numerical exploit)
                return 1e3
            val = ch.bound(alpha)
            return val if np.isfinite(val) else 1e3
        except Exception:
            return 1e3
    best = None
    for s in starts:
        r = minimize(f, s, method="Nelder-Mead", options=dict(maxfev=300 * len(s), xatol=1e-4, fatol=1e-6, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    modes, k0 = build(fam, best.x)
    out = dict(family=fam, alpha=alpha, beta=beta, F=float(best.fun), F_osaka=V["F_osaka"], modes=[list(map(float, m)) for m in modes],
               k0=list(map(float, k0)), x=best.x.tolist(), nfev=int(best.nfev), seconds=time.time() - t0)
    json.dump(out, open(os.path.join(HERE, "results", f"chain_{fam}_{alpha:g}_{beta:g}.json"), "w"), indent=1)
    print(f"{fam} {alpha:g} {beta:g}: F {best.fun:.5f}  Osaka {V['F_osaka']:.5f}  gain {V['F_osaka'] - best.fun:.5f}  {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:] or ["N1", "A", "B"]
    fams = [a for a in args if ":" not in a]
    jobs = [(f, p) for f in fams for p in POINTS] + [(a.split(":")[0], tuple(map(float, a.split(":")[1].split(",")))) for a in args if ":" in a]
    with Pool(len(jobs)) as P:
        P.map(job, jobs, chunksize=1)
