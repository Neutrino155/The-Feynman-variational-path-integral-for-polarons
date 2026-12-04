"""Forward-KL (moment-matching) projection of the exact path measure onto the reversible two-body family:
fit (M, k, a, b) to the exact density correlator Phi(q, tau) at five momenta and to W(tau), then sigma and mu from the
fitted trial's full correlator.  Complements the reverse-KL (free-energy) projection of varopt.py.
Writes results/fwdfit_<a>_<b>.json."""
import os, sys, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
import twobody as TB
from response import W_GRID, sigma_from_gamma, W_implied
from varresp import trial_phi


def job(fn):
    X = json.load(open(fn)); a, b = X["alpha"], X["beta"]
    D = json.load(open(os.path.join(HERE, "results", f"response_{a:g}_{b:g}.json"))); ex = D["exact"]
    V = json.load(open(os.path.join(HERE, "results", f"varopt_{a:g}_{b:g}.json"))); p = V["params"]
    q = np.array(X["q"]); tq = np.array(X["tau"]); Pe = np.array(X["Phi"]); dPe = np.maximum(np.array(X["dPhi"]), 2e-3)
    tau = np.array(ex["tau"]); We = np.array(ex["W"]); dWe = np.maximum(np.array(ex["dW"]), 2e-3 * We)
    m = tau >= 0.1

    def tb_of(x):
        M, k, aa, bb = np.exp(x)
        return TB.TwoBody(M, k, aa, bb, b, lmax=8, nstate=10)

    def res(x):
        try:
            tb = tb_of(x)
            return np.concatenate([((trial_phi(tb, q, tq) - Pe) / dPe).ravel(), ((tb.msd(tau) - We) / dWe)[m]])
        except Exception:
            return 1e3 * np.ones(Pe.size + m.sum())
    x0 = np.log([p["M"], p["k"], max(p["a"], 1e-3), max(p["b"], 1e-3)])
    r = least_squares(res, x0, diff_step=1e-3, max_nfev=150)
    tb = tb_of(r.x)
    sig, _ = sigma_from_gamma(W_GRID, tb.gamma(a, W_GRID))
    mu = float(1 / tb.gamma(a, np.array([1e-3]))[0])
    Wi = W_implied(tau, sig, b)
    chi0 = float(np.sum(res(x0) ** 2))
    out = dict(alpha=a, beta=b, params=dict(zip("Mkab", np.exp(r.x).tolist())), chi2=float(np.sum(r.fun ** 2)), chi2_var=chi0,
               n=int(r.fun.size), mu=mu, sigma=sig.tolist(), W_trial_maxdev=float(np.max(np.abs(tb.msd(tau) / We - 1)[m])),
               W_implied_maxdev=float(np.max(np.abs(Wi / We - 1)[m])), Phi_maxabs=float(np.max(np.abs(trial_phi(tb, q, tq) - Pe))))
    json.dump(out, open(os.path.join(HERE, "results", f"fwdfit_{a:g}_{b:g}.json"), "w"))
    print(f"{a:g} {b:g}: chi2 {out['chi2']:.0f}/{out['n']} (variational trial {chi0:.0f}) mu_fwd {mu:.4g} (FHIP {D['fhip']['mu']:.4g}, var {json.load(open(os.path.join(HERE,'results',f'varresp_{a:g}_{b:g}.json')))['mu']:.4g})"
          f"  W dev trial {out['W_trial_maxdev']:.3f} sigma {out['W_implied_maxdev']:.3f}  Phi {out['Phi_maxabs']:.3f}  M {out['params']['M']:.3g}", flush=True)


if __name__ == "__main__":
    fs = sorted(f for f in glob.glob(os.path.join(HERE, "results", "charfn_*.json")) if "1_5" not in f)
    if len(sys.argv) > 1:
        fs = [os.path.join(HERE, "results", f"charfn_{s}.json") for s in sys.argv[1:]]
    with Pool(len(fs)) as P:
        P.map(job, fs)
