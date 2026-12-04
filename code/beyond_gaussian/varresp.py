"""Response of the variationally optimised two-body trial ("variational non-Gaussian memory function") and its
checks against the exact sampled data.
For each results/varopt_<a>_<b>.json: sigma(Omega) and mu from the FHIP memory function with the trial's full density
correlator (twobody.gamma); W(tau) implied by that sigma and the trial's own W(tau), both against the exact W from
results/response_*.json; the trial's density correlator against results/charfn_*.json.
Writes results/varresp_<a>_<b>.json."""
import os, sys, json, glob
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np
from multiprocessing import Pool
import twobody as TB
from response import W_GRID, sigma_from_gamma, W_implied


def trial_phi(tb, q, tau):
    occ, A = tb.formfactors(tb.c * np.asarray(q))
    tau = np.asarray(tau)
    rel = np.zeros((len(tau), len(q)))
    for a_, i in enumerate(occ):
        for j in range(len(tb.E)):
            rel += tb.p[i] * np.exp(-(tb.E[j] - tb.E[i]) * tau)[:, None] * A[a_, j][None, :]
    cm = tau * (1 - tau / tb.beta) / (1 + tb.M)
    return rel * np.exp(-np.asarray(q)[None, :] ** 2 * cm[:, None] / 2)


def job(fn):
    V = json.load(open(fn)); a, b = V["alpha"], V["beta"]
    p = V["params"]
    tb = TB.TwoBody(p["M"], p["k"], p["a"], p["b"], b, lmax=8, nstate=10)
    Gam = tb.gamma(a, W_GRID)
    sig, _ = sigma_from_gamma(W_GRID, Gam)
    mu = float(1 / tb.gamma(a, np.array([1e-3]))[0])
    out = dict(alpha=a, beta=b, mu=mu, sigma=sig.tolist(), F_var=V["F_var"], F_osaka=V["F_osaka"])
    R = os.path.join(HERE, "results", f"response_{a:g}_{b:g}.json")
    if os.path.exists(R):
        D = json.load(open(R)); ex = D["exact"]; tau = np.array(ex["tau"]); W = np.array(ex["W"])
        Wi = W_implied(tau, sig, b); Wt = tb.msd(tau)
        m = tau >= 0.1
        out.update(F_exact=ex["F"], dF_exact=ex["dF"], mu_fhip=D["fhip"]["mu"], mu_t1=D["tier1"]["mu"], mu_t2=D["tier2"]["mu"],
                   mu_t3=D["tier3"]["mu"], mu_t3f=D["tier3_fhip_prior"]["mu"], tau=tau.tolist(), W_exact=W.tolist(),
                   W_implied=Wi.tolist(), W_trial=Wt.tolist(),
                   W_implied_maxdev=float(np.max(np.abs(Wi / W - 1)[m])), W_trial_maxdev=float(np.max(np.abs(Wt / W - 1)[m])),
                   fhip_W_maxdev=D["fhip"]["W_maxdev"])
        # FHIP trial's own W for reference
        from twobody import feynman_twobody
        out["W_feynman_trial_maxdev"] = float(np.max(np.abs(feynman_twobody(ex["v"], ex["w"], b).msd(tau) / W - 1)[m]))
    Cf = os.path.join(HERE, "results", f"charfn_{a:g}_{b:g}.json")
    if os.path.exists(Cf):
        X = json.load(open(Cf)); tq = np.array(X["tau"]); q = np.array(X["q"]); Pe = np.array(X["Phi"])
        Pt = trial_phi(tb, q, tq)
        from twobody import feynman_twobody
        PF = trial_phi(feynman_twobody(V["v"], V["w"], b), q, tq)
        out.update(charfn_q=q.tolist(), charfn_tau=tq.tolist(), Phi_exact=Pe.tolist(), Phi_trial=Pt.tolist(), Phi_feynman=PF.tolist(),
                   Phi_trial_maxabs=float(np.max(np.abs(Pt - Pe))), Phi_feynman_maxabs=float(np.max(np.abs(PF - Pe))))
    json.dump(out, open(os.path.join(HERE, "results", f"varresp_{a:g}_{b:g}.json"), "w"))
    s = f"{a:g} {b:g}: F osaka {V['F_osaka']:.4f} var {V['F_var']:.4f} exact {out.get('F_exact', np.nan):.4f} | mu var {mu:.4g} FHIP {out.get('mu_fhip', np.nan):.4g}"
    s += f" t2 {out.get('mu_t2', np.nan):.4g} t3 {out.get('mu_t3', np.nan):.4g}/{out.get('mu_t3f', np.nan):.4g} | W dev: sigma {out.get('W_implied_maxdev', np.nan):.3f} trial {out.get('W_trial_maxdev', np.nan):.3f} (FHIP {out.get('fhip_W_maxdev', np.nan):.3f}, Feynman trial {out.get('W_feynman_trial_maxdev', np.nan):.3f})"
    if "Phi_trial_maxabs" in out:
        s += f" | Phi maxdev trial {out['Phi_trial_maxabs']:.4f} Feynman {out['Phi_feynman_maxabs']:.4f}"
    print(s, flush=True)


if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(HERE, "results", "varopt_*.json")))
    with Pool(min(len(fs), 11)) as P:
        P.map(job, fs)
