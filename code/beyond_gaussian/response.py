"""Non-Gaussian finite-temperature response of the Frohlich polaron: three tiers, tested against exact W(tau).

  exact  : bridge SMC (smc_bridge.py) -> F_pol and the imaginary-time MSD W(tau), several independent runs
  tier 1 : anharmonic two-body trial (twobody.py) fitted to W(tau); FHIP memory function with the full
           non-Gaussian density correlator -> sigma(Omega), mu
  tier 2 : Thornber self-consistency (FDT closure) started from tier 1
  tier 3 : maximum-entropy reconstruction of Re sigma(Omega) from W(tau), positivity and f-sum,
           with the tier-2 spectrum as default model
usage: python response.py GPU ALPHA BETA [NSEED]  -> results/response_<alpha>_<beta>.json
"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "continuum_and_lattice"))
import numpy as np
from scipy.optimize import least_squares, minimize

W_GRID = np.concatenate([np.linspace(0.005, 0.5, 100), np.linspace(0.51, 40, 800)])


# ------------------------------------------------------------------------------------------ kernels
def W_from_sigma(tau, Om, resig, beta):
    """Exact identity (Sec. 8.5): W(tau) = (2/pi) int dOm Re sigma/Om [cosh(b Om/2) - cosh(Om(b/2 - tau))]/sinh(b Om/2)."""
    dO = np.gradient(Om)
    a = beta * Om / 2
    K = (1 - np.exp(-Om[None, :] * tau[:, None]) - np.exp(-Om[None, :] * (beta - tau[:, None])) + np.exp(-2 * a[None, :])) / (1 - np.exp(-2 * a[None, :]))
    return 2 / np.pi * (K * (resig / Om * dO)[None, :]).sum(1), K * (2 / np.pi / Om * dO)[None, :]


def W_implied(tau, resig, beta):
    """W(tau) implied by a spectrum on W_GRID, with the f-sum weight missing from the grid (a Drude peak narrower
    than the lowest grid frequency, as at low T) restored at Omega -> 0, where the kernel gives tau(1 - tau/beta)."""
    tau = np.asarray(tau); resig = np.asarray(resig)
    D = max(np.pi / 2 - np.sum(resig * np.gradient(W_GRID)), 0.0)
    return W_from_sigma(tau, W_GRID, resig, beta)[0] + 2 / np.pi * D * tau * (1 - tau / beta)


def sigma_from_gamma(Om, Gam):
    from fva import KK_real
    ReChi = KK_real(Om, Gam)
    return Gam / ((Om - ReChi) ** 2 + Gam ** 2), ReChi


# ------------------------------------------------------------------------------------------ exact data
def exact(alpha, beta, nseed=6, gpu_guide=None):
    import jax
    from smc_bridge import free_energy, msd_from_hist
    from pvpi import continuum as C
    v, w, Fv = C.solve(beta, [(alpha, 1.0)])
    s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]) * np.sqrt(3.42 / v)
    c = np.array([v - w, 0, 0, 0, 0, 0.0])
    mfile = os.path.join(HERE, "amortised", "data", "drift_model.json")
    if os.path.exists(mfile):
        sys.path.insert(0, os.path.join(HERE, "amortised"))
        from models import DriftModel
        c, w_g = DriftModel.load(mfile).predict(alpha, v, w)
    else:
        w_g = w
    dt = 0.005 if alpha <= 6 else 0.0025
    nsteps = int(np.ceil(beta / dt / 25)) * 25
    Fs, Ws, ess = [], [], []
    for sd in range(nseed):
        F, e, hist = free_energy(jax.random.PRNGKey(sd), c, s, w_g, alpha, beta, N=8192, nsteps=nsteps, R=25)
        tau, W = msd_from_hist(hist, beta, nlag=48)
        Fs.append(F); Ws.append(W); ess.append(e)
    Ws = np.array(Ws)
    return dict(F=float(np.mean(Fs)), dF=float(np.std(Fs) / np.sqrt(nseed)), tau=tau.tolist(), W=Ws.mean(0).tolist(),
                dW=(Ws.std(0) / np.sqrt(nseed)).tolist(), ESS=float(np.mean(ess)), F_osaka=float(Fv), v=float(v), w=float(w))


# ------------------------------------------------------------------------------------------ tier 1
def tier1(alpha, beta, tau, W, dW, v, w):
    from twobody import TwoBody
    M0 = (v * v - w * w) / (w * w); mu0 = M0 / (1 + M0)
    x0 = np.log([M0, mu0 * v * v, 1e-3, 1e-3])

    def model(x):
        M, k, a, b = np.exp(x)
        return TwoBody(M, k, a, b, beta).msd(np.asarray(tau))
    r = least_squares(lambda x: (model(x) - W) / np.maximum(dW, 1e-3 * np.asarray(W)), x0, diff_step=1e-3, max_nfev=200)
    M, k, a, b = np.exp(r.x)
    tb = TwoBody(M, k, a, b, beta)
    Gam = tb.gamma(alpha, W_GRID)
    mu = 1 / tb.gamma(alpha, np.array([1e-3]))[0]
    sig, _ = sigma_from_gamma(W_GRID, Gam)
    return dict(params=dict(M=M, k=k, a=a, b=b), chi2=float(np.sum(r.fun ** 2)), mu=float(mu), sigma=sig.tolist(),
                W_fit=model(r.x).tolist())


def fhip(alpha, beta, v, w):
    """FHIP with Feynman's trial, evaluated through its exact two-body spectral representation (accurate at all
    frequencies, unlike quadrature on the contour)."""
    from twobody import feynman_twobody
    tb = feynman_twobody(v, w, beta)
    Gam = tb.gamma(alpha, W_GRID)
    sig, _ = sigma_from_gamma(W_GRID, Gam)
    return dict(mu=float(1 / tb.gamma(alpha, np.array([1e-3]))[0]), sigma=sig.tolist())


# ------------------------------------------------------------------------------------------ tier 2
def tier2(alpha, beta, sig0, it=40, mix=0.5, Tmax=150.0, dt=0.005, tol=2e-3):
    """Thornber self-consistency with adaptive damping: a step is accepted only if the fixed-point residual does
    not grow and Re sigma stays non-negative; otherwise the mixing is halved.  Reports convergence honestly."""
    from thornber import G_from_sigma, S_from_G, Sigma_from_S
    from fva import tgrid
    t, wt = tgrid(Tmax, dt)

    def F(sig):
        G = G_from_sigma(W_GRID, sig.real, beta, t)
        S = S_from_G(G, t, beta, alpha)
        chi = Sigma_from_S(S, t, wt, W_GRID)
        return 1j / (W_GRID - chi)
    sig = np.asarray(sig0, complex)
    new = F(sig); res = np.linalg.norm(new.real - sig.real) / np.linalg.norm(sig.real)
    hist = [res]
    for k in range(it):
        if res < tol or mix < 1 / 128:
            break
        trial = mix * new + (1 - mix) * sig
        if np.min(trial.real) < -1e-6 * np.max(trial.real):
            mix /= 2; continue
        new_t = F(trial); res_t = np.linalg.norm(new_t.real - trial.real) / np.linalg.norm(trial.real)
        if res_t > 1.2 * res or not np.isfinite(res_t) or np.min(new_t.real) < -1e-3 * np.max(new_t.real):
            mix /= 2; continue
        sig, new, res = trial, new_t, res_t
        hist.append(res)
    resig = sig.real
    return dict(mu=float(resig[0]), sigma=resig.tolist(), converged=bool(res < tol), residual=float(res), mix=float(mix),
                residual_history=[float(h) for h in hist])


# ------------------------------------------------------------------------------------------ tier 3
def tier3(beta, tau, W, dW, prior):
    """Max-ent: minimise chi^2/2 - lam * S[sigma | prior] with sigma >= 0 and the f-sum rule as a soft constraint;
    lam chosen so that chi^2 ~ number of data points."""
    tau = np.asarray(tau); W = np.asarray(W); err = np.maximum(np.asarray(dW), 2e-3 * W)
    Om = W_GRID; dO = np.gradient(Om)
    _, K = W_from_sigma(tau, Om, np.ones_like(Om), beta)
    m = np.maximum(np.asarray(prior), 1e-8)
    fsum = np.pi / 2 - np.sum(m[-1] * Om[-1] ** 2 / Om[-1])          # tail beyond the grid, ~ c/Om^2

    def solve(lam):
        def f(y):
            s = m * np.exp(y)
            res = (K @ s - W) / err
            ent = np.sum((s - m - s * y) * dO)
            fs = (np.sum(s * dO) - fsum) / 0.01
            val = 0.5 * res @ res - lam * ent + 0.5 * fs * fs
            g = (K.T @ (res / err)) * s - lam * (-s * y * dO) + fs / 0.01 * dO * s
            return val, g
        r = minimize(f, np.zeros_like(Om), jac=True, method="L-BFGS-B", options=dict(maxiter=3000))
        s = m * np.exp(r.x)
        return s, float(np.sum(((K @ s - W) / err) ** 2))
    best = None
    for lam in np.geomspace(1e3, 1e-3, 13):
        s, c2 = solve(lam)
        best = (lam, s, c2)
        if c2 <= len(W):
            break
    lam, s, c2 = best
    return dict(mu=float(s[0]), sigma=s.tolist(), lam=float(lam), chi2=c2, n=len(W))


if __name__ == "__main__":
    alpha, beta = float(sys.argv[2]), float(sys.argv[3]); nseed = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    t0 = time.time()
    ex = exact(alpha, beta, nseed)
    print(f"exact: F={ex['F']:.4f}+-{ex['dF']:.4f} (Osaka {ex['F_osaka']:.4f}) ESS={ex['ESS']:.2f}  {time.time()-t0:.0f}s", flush=True)
    fh = fhip(alpha, beta, ex["v"], ex["w"])
    t1 = tier1(alpha, beta, ex["tau"], np.array(ex["W"]), np.array(ex["dW"]), ex["v"], ex["w"])
    print(f"FHIP mu={fh['mu']:.4f}   tier1 mu={t1['mu']:.4f} params={t1['params']} chi2={t1['chi2']:.1f}", flush=True)
    t2 = tier2(alpha, beta, t1["sigma"])
    print(f"tier2 mu={t2['mu']:.4f}", flush=True)
    t3 = tier3(beta, ex["tau"], ex["W"], ex["dW"], t2["sigma"])
    t3f = tier3(beta, ex["tau"], ex["W"], ex["dW"], fh["sigma"])
    print(f"tier3 mu={t3['mu']:.4f} (FHIP prior: {t3f['mu']:.4f}) lam={t3['lam']:.3g} chi2={t3['chi2']:.1f}/{t3['n']}", flush=True)
    # W(tau) implied by each spectrum, for the comparison with the exact data
    tau = np.array(ex["tau"])
    err = np.maximum(np.array(ex["dW"]), 2e-3 * np.array(ex["W"]))
    for name, d in (("fhip", fh), ("tier1", t1), ("tier2", t2), ("tier3", t3), ("tier3_fhip_prior", t3f)):
        Wi = W_implied(tau, d["sigma"], beta)
        d["W_implied"] = Wi.tolist(); d["W_chi2"] = float(np.sum(((Wi - np.array(ex["W"])) / err) ** 2))
        d["W_maxdev"] = float(np.max(np.abs(Wi / np.array(ex["W"]) - 1)[tau >= 0.1]))      # grid ends at Omega = 40
        print(f"  {name}: mu={d['mu']:.4f}  W chi2={d['W_chi2']:.1f}/{len(tau)}  max dev={d['W_maxdev']:.4f}", flush=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(alpha=alpha, beta=beta, Om=W_GRID.tolist(), exact=ex, fhip=fh, tier1=t1, tier2=t2, tier3=t3, tier3_fhip_prior=t3f, seconds=time.time() - t0),
              open(os.path.join(HERE, "results", f"response_{alpha:g}_{beta:g}.json"), "w"))
    print("done", time.time() - t0, flush=True)
