"""Response and checks for the optimised chain trials (chainopt.py): mu (exact contour), sigma(Omega) (closed form),
W(tau) of the trial and implied by its sigma against the exact W, the projected-Thornber violation
C = max |W[sigma] / W_trial - 1|, and the density correlator against the sampled one.
usage: python chainresp.py [FAM ...] -> results/chainresp_<FAM>_<a>_<b>.json"""
import os, sys, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from multiprocessing import Pool
import jchain as J
from response import W_GRID, sigma_from_gamma, W_implied


def chain_phi(ch, q, tau):
    tau = np.asarray(tau); q = np.asarray(q)
    P = np.exp(-q[None, :] ** 2 * (tau * (1 - tau / ch.beta) / ch.Mtot)[:, None] / 2)
    for c, m in zip(ch.c, ch.modes):
        P = P * m.phi(c * q, tau)[0]
    return P


def job(fn):
    R = json.load(open(fn)); fam, a, b = R["family"], R["alpha"], R["beta"]
    ch = J.Chain([tuple(m) for m in R["modes"]], R["k0"], b)
    mu = float(ch.mobility(a))
    sig, _ = sigma_from_gamma(W_GRID, ch.gamma(a, W_GRID))
    out = dict(family=fam, alpha=a, beta=b, F=R["F"], F_osaka=R["F_osaka"], mu=mu, sigma=sig.tolist())
    D = json.load(open(os.path.join(HERE, "results", f"response_{a:g}_{b:g}.json"))); ex = D["exact"]
    tau = np.array(ex["tau"]); We = np.array(ex["W"]); m = tau >= 0.1
    Wt = ch.W(tau); Wi = W_implied(tau, sig, b)
    out.update(F_exact=ex["F"], mu_fhip=D["fhip"]["mu"], tau=tau.tolist(), W_exact=We.tolist(), W_trial=Wt.tolist(), W_implied=Wi.tolist(),
               W_trial_maxdev=float(np.max(np.abs(Wt / We - 1)[m])), W_implied_maxdev=float(np.max(np.abs(Wi / We - 1)[m])),
               C=float(np.max(np.abs(Wi / Wt - 1)[m])), W_trial_end=float(Wt[-1] / We[-1] - 1))
    Cf = os.path.join(HERE, "results", f"charfn_{a:g}_{b:g}.json")
    if os.path.exists(Cf):
        X = json.load(open(Cf)); Pe = np.array(X["Phi"]); Pt = chain_phi(ch, X["q"], X["tau"])
        out.update(Phi_trial=Pt.tolist(), Phi_maxabs=float(np.max(np.abs(Pt - Pe))))
    json.dump(out, open(os.path.join(HERE, "results", f"chainresp_{fam}_{a:g}_{b:g}.json"), "w"))
    print(f"{fam} {a:g} {b:g}: gain {R['F_osaka'] - R['F']:.4f} of gap {R['F_osaka'] - ex['F']:.4f} | mu {mu:.4g} (FHIP {D['fhip']['mu']:.4g}) |"
          f" W trial dev {out['W_trial_maxdev']:.3f} (end {out['W_trial_end']:+.3f}) W[sigma] dev {out['W_implied_maxdev']:.3f} C {out['C']:.3f}"
          + (f" Phi {out['Phi_maxabs']:.3f}" if "Phi_maxabs" in out else ""), flush=True)


if __name__ == "__main__":
    fams = sys.argv[1:] or ["N1", "A", "B"]
    fs = sorted(f for fam in fams for f in glob.glob(os.path.join(HERE, "results", f"chain_{fam}_*.json")))
    with Pool(min(len(fs), 24)) as P:
        P.map(job, fs)
