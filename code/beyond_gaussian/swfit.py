"""Fit the switching trial (switching.py) to the exact imaginary-time data (bridge SMC): density correlator
Phi(q, tau) at five momenta and W(tau); optionally with the projected Thornber condition as a penalty
(the W implied by the trial's FHIP conductivity must equal the trial's own W).  Then mobility, sigma(Omega) and checks.
usage: python swfit.py K [lam] [a_b ...] -> results/swfit_K<K>_lam<lam>_<a>_<b>.json"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
import switching as SW
from response import W_GRID, sigma_from_gamma, W_implied
TAGS = ["1_1", "1_2", "1_5", "3_1", "3_2", "3_5", "5_1", "5_2", "5_5", "5.25_20", "6.5_20"]
OMc = np.concatenate([np.linspace(0.005, 0.5, 40), np.linspace(0.52, 40, 260)])


def unpack(x, K, beta):
    D = 0.02 + 0.98 / (1 + np.exp(-x[0])); s1, s2 = np.exp(x[1]), np.exp(x[2])      # total mass 1/D <= 50
    g1max = (1 - D) / (2 * s1 ** 2)
    g1 = g1max / (1 + np.exp(-np.asarray(x[3:3 + K])))
    pi = np.exp(np.concatenate([[0.0], x[3 + K:3 + 2 * K - 1]]))
    a = np.asarray(x[3 + 2 * K - 1:])
    return SW.Switching(D, s1, s2, g1, pi, a, beta, L=12)


def nparams(K):
    return 3 + K + (K - 1) + K * (K - 1) // 2


def job(arg):
    K, lam, tag = arg
    t0 = time.time()
    X = json.load(open(os.path.join(HERE, "results", f"charfn_{tag}.json")))
    D_ = json.load(open(os.path.join(HERE, "results", f"response_{tag}.json"))); ex = D_["exact"]; a_, b_ = D_["alpha"], D_["beta"]
    q = np.array(X["q"]); tq = np.array(X["tau"]); Pe = np.array(X["Phi"]); dPe = np.maximum(np.array(X["dPhi"]), 2e-3)
    tau = np.array(ex["tau"]); We = np.array(ex["W"]); dWe = np.maximum(np.array(ex["dW"]), 2e-3 * We); m = tau >= 0.1
    v, w = ex["v"], ex["w"]
    D0 = w * w / v / v
    x0 = np.zeros(nparams(K)); x0[0] = np.log((D0 - 0.02) / (1 - D0)) if D0 > 0.03 else -3.0; x0[1] = 0.5 * np.log(0.7 * (1 - D0) / (2 * v)); x0[2] = 0.5 * np.log(0.3 * (1 - D0) / (2 * 3 * v))
    x0[3:3 + K] = np.linspace(-1, 1, K) if K > 1 else 0.0

    def resid(x):
        tr = unpack(x, K, b_)
        P, comp = tr.phi(q, tq)
        if comp.min() < 0.995:
            raise ValueError
        return tr, np.concatenate([((P.real - Pe) / dPe).ravel(), ((tr.W(tau) - We) / dWe)[m]])

    def loss(x):
        try:
            tr, r = resid(x)
            val = float(r @ r)
            if lam > 0:
                sig, _ = sigma_from_gamma(OMc, tr.gamma(a_, OMc))
                import response as R
                saved = R.W_GRID; R.W_GRID = OMc
                Wi = R.W_implied(tau[m], sig, b_); R.W_GRID = saved
                val += lam * float(np.sum(((Wi - tr.W(tau[m])) / dWe[m]) ** 2))
            return val
        except Exception:
            return 1e9
    best = None
    for s in ([x0] + ([x0 + np.r_[0, 0, 0, np.linspace(-2, 2, K), np.zeros(nparams(K) - 3 - K)]] if K > 1 else [])):
        r = minimize(loss, s, method="Nelder-Mead", options=dict(maxfev=(500 if K < 4 else 300) * len(s), xatol=1e-5, fatol=1e-4, adaptive=True))
        r = minimize(loss, r.x, method="Powell", options=dict(maxfev=200 * len(s), xtol=1e-4, ftol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    tr, r = resid(best.x)
    chi2 = float(r @ r)
    sig, _ = sigma_from_gamma(W_GRID, tr.gamma(a_, W_GRID))
    mu = float(tr.mobility(a_)) if b_ <= 5 else float("nan")
    Wt = tr.W(tau); Wi = W_implied(tau, sig, b_)
    out = dict(K=K, lam=lam, alpha=a_, beta=b_, x=best.x.tolist(), D=tr.D, s1=tr.s1, s2=tr.s2, g1=tr.g1.tolist(), g2=tr.g2.tolist(),
               pi=tr.pi.tolist(), chi2=chi2, n=int(r.size), mu=mu, mu_fhip=D_["fhip"]["mu"], sigma=sig.tolist(), W_trial=Wt.tolist(),
               W_implied=Wi.tolist(), W_trial_maxdev=float(np.max(np.abs(Wt / We - 1)[m])), W_trial_end=float(Wt[-1] / We[-1] - 1),
               W_implied_maxdev=float(np.max(np.abs(Wi / We - 1)[m])), C=float(np.max(np.abs(Wi / Wt - 1)[m])),
               Phi_maxabs=float(np.max(np.abs(tr.phi(q, tq)[0].real - Pe))), seconds=time.time() - t0)
    json.dump(out, open(os.path.join(HERE, "results", f"swfit_K{K}_lam{lam:g}_{tag}.json"), "w"))
    print(f"K={K} lam={lam:g} {tag}: chi2 {chi2:.0f}/{r.size}  mu {mu:.4g} (FHIP {out['mu_fhip']:.4g})  W trial dev {out['W_trial_maxdev']:.3f} (end {out['W_trial_end']:+.3f})"
          f"  W[sigma] dev {out['W_implied_maxdev']:.3f}  C {out['C']:.3f}  Phi {out['Phi_maxabs']:.3f}  D {tr.D:.3f} g1 {np.round(tr.g1, 2)} pi {np.round(tr.pi, 2)}  {out['seconds']:.0f}s", flush=True)


def safe(arg):
    try:
        job(arg)
    except Exception as e:
        print("FAILED", arg, repr(e)[:200], flush=True)


if __name__ == "__main__":
    K = int(sys.argv[1]); lam = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    tags = sys.argv[3:] or TAGS
    with Pool(len(tags)) as P:
        P.map(safe, [(K, lam, t) for t in tags], chunksize=1)
