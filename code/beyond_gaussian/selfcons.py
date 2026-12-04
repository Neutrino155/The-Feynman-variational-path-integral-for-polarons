"""Thornber condition projected onto the reversible two-body family.
For the optimal Gaussian, stationarity of F is equivalent to Thornber's closure: the conductivity computed from the
trial (FHIP memory function), fed back through the exact identity eq:FDT, regenerates the trial's own W(tau).
For a finite family this cannot hold exactly; we measure the violation
    C(theta) = max_tau |W[sigma_FHIP(theta)](tau) / W_trial(theta)(tau) - 1|
at the reverse-KL (variational) optimum and at the forward-KL (data) fit, and solve the projected condition
    min_theta sum_tau [(W[sigma_FHIP(theta)] - W_trial(theta)) / W_trial]^2  (+ small pull to the variational optimum)
reporting mu and the deviation from the exact W.  usage: python selfcons.py [a_b ...]"""
import os, sys, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from scipy.optimize import least_squares
from multiprocessing import Pool
import twobody as TB
from response import W_GRID, sigma_from_gamma, W_implied
OM = np.concatenate([np.linspace(0.005, 0.5, 40), np.linspace(0.52, 40, 260)])      # coarser grid for the solve


def Wimp_coarse(tau, sig, beta):
    import response as R
    saved = R.W_GRID; R.W_GRID = OM
    try:
        return R.W_implied(tau, sig, beta)
    finally:
        R.W_GRID = saved


def job(tag):
    D = json.load(open(os.path.join(HERE, "results", f"response_{tag}.json"))); ex = D["exact"]; a, b = D["alpha"], D["beta"]
    V = json.load(open(os.path.join(HERE, "results", f"varopt_{tag}.json"))); p = V["params"]
    tau = np.array(ex["tau"]); We = np.array(ex["W"]); m = tau >= 0.1; tau_m = tau[m]
    out = dict(alpha=a, beta=b)

    def evalx(x, grid=OM):
        M, k, aa, bb = np.exp(x)
        tb = TB.TwoBody(M, k, aa, bb, b, lmax=8, nstate=8)
        sig, _ = sigma_from_gamma(grid, tb.gamma(a, grid))
        return tb, sig
    x_var = np.log([p["M"], p["k"], max(p["a"], 1e-3), max(p["b"], 1e-3)])
    for name, x in (("var", x_var),) + ((("fwd", np.log(list(json.load(open(os.path.join(HERE, "results", f"fwdfit_{tag}.json")))["params"].values()))),)
                                         if os.path.exists(os.path.join(HERE, "results", f"fwdfit_{tag}.json")) else ()):
        tb, sig = evalx(x)
        Wt = tb.msd(tau_m); Wi = Wimp_coarse(tau_m, sig, b)
        out[f"C_{name}"] = float(np.max(np.abs(Wi / Wt - 1)))

    def res(x):
        tb, sig = evalx(x)
        Wt = tb.msd(tau_m); Wi = Wimp_coarse(tau_m, sig, b)
        return np.concatenate([(Wi - Wt) / Wt, 0.01 * (x - x_var)])
    r = least_squares(res, x_var, diff_step=1e-3, max_nfev=60)
    tb, sig = evalx(r.x, W_GRID)
    mu = float(1 / tb.gamma(a, np.array([1e-3]))[0])
    Wt = tb.msd(tau); Wi = W_implied(tau, sig, b)
    out.update(params=dict(zip("Mkab", np.exp(r.x).tolist())), mu_sc=mu, sigma=sig.tolist(), C_sc=float(np.max(np.abs(Wi[m] / Wt[m] - 1))),
               W_sc_exact_maxdev=float(np.max(np.abs(Wi[m] / We[m] - 1))), mu_fhip=D["fhip"]["mu"])
    json.dump(out, open(os.path.join(HERE, "results", f"selfcons_{tag}.json"), "w"))
    print(f"{tag}: consistency violation var {out.get('C_var', np.nan):.3f} fwd {out.get('C_fwd', np.nan):.3f} -> solved {out['C_sc']:.3f};"
          f" mu_sc {mu:.4g} (FHIP {D['fhip']['mu']:.4g}); W(sigma_sc) vs exact {out['W_sc_exact_maxdev']:.3f}; M {out['params']['M']:.3g}", flush=True)


if __name__ == "__main__":
    tags = sys.argv[1:] or ["1_1", "1_2", "3_1", "3_2", "3_5", "5_1", "5_2", "5_5"]
    with Pool(len(tags)) as P:
        P.map(job, tags)
