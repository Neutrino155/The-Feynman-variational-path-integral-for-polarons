"""Continuum (Frohlich) sweeps: Feynman/Osaka solution and FHIP mobility on a dense (alpha, T) grid, the
T = 0 solution on a fine alpha grid compared with diagrammatic Monte Carlo, and dense mobility curves;
diagnostics against known limits and between independent evaluations.

Outputs: figs/my_T0.pdf (Sec. 5.3), figs/my_mobility.pdf (Sec. 8.7), code/data/bench_continuum.json,
code/data/diagnostics/bench_continuum.json
"""
import os
import numpy as np
from pvpi import util, continuum as C

PARAMS = dict(alphas=list(np.round(np.arange(0.25, 12.01, 0.25), 3)),
              T=list(np.round(np.geomspace(0.04, 8.0, 36), 5)),
              T0_alpha=list(np.round(np.linspace(0.05, 15.0, 300), 4)),
              mob_alpha=[1.0, 2.5, 4.0, 6.0], mob_T=list(np.round(np.geomspace(0.1, 20.0, 160), 5)))
DMC = os.path.join(util.DATA, "reference", "diagmc_froehlich3d_hahn2018.csv")


def _T0(alpha):
    v, w, E = C.solve(np.inf, [(alpha, 1.0)])
    return [alpha, v, w, E, C.mass_T0(v, w, alpha)]


def _mob(alpha):
    rows, x0 = [], None
    for T in sorted(PARAMS["mob_T"], reverse=True):
        b = 1 / T
        v, w, F = C.solve(b, [(alpha, 1.0)], x0); x0 = (v, w)
        rows.append([T, v, w, C.mobility(v, w, b, [(alpha, 1.0)])])
    return dict(alpha=alpha, rows=sorted(rows))


def _row(alpha):
    """All temperatures for one alpha, warm-started from high to low temperature."""
    out = []; x0 = None
    for T in sorted(PARAMS["T"], reverse=True):
        beta = 1.0 / T
        v, w, F = C.solve(beta, [(alpha, 1.0)], x0); x0 = (v, w)
        mu = C.mobility(v, w, beta, [(alpha, 1.0)])
        out.append([T, v, w, F, mu])
    v0, w0, E0 = C.solve(np.inf, [(alpha, 1.0)])
    return dict(alpha=alpha, rows=sorted(out), T0=[v0, w0, E0, C.mass_T0(v0, w0, alpha)])


def compute():
    res = util.pmap(_row, PARAMS["alphas"])
    t0 = util.pmap(_T0, PARAMS["T0_alpha"], chunksize=4)
    mob = util.pmap(_mob, PARAMS["mob_alpha"])
    return dict(results=res, T0=t0, mobility=mob)


def _weak_strong():
    """Fit the weak- and strong-coupling coefficients of the T = 0 bound."""
    aw = np.array([0.02, 0.04, 0.06, 0.08, 0.1])
    ew = np.array([C.solve(np.inf, [(a, 1.0)])[2] for a in aw])
    c2 = np.polyfit(aw, (ew + aw) / aw ** 2, 1)[1]           # (E + alpha)/alpha^2 -> c2
    as_ = np.array([20.0, 25.0, 30.0, 40.0, 50.0])
    es = np.array([C.solve(np.inf, [(a, 1.0)])[2] for a in as_])
    p = np.polyfit(1 / as_ ** 2, es + as_ ** 2 / (3 * np.pi), 1)
    return dict(weak_c2=c2, weak_c2_exact=-1 / 81, strong_const=p[1], strong_const_exact=-3 * np.log(2) - 0.75)


def _contour_vs_direct():
    """DC mobility from the contour formula against Gamma(Omega -> 0) from direct real-time integration,
    and the f-sum rule from the direct memory function."""
    out = []
    for alpha, beta in [(1.0, 1.0), (1.0, 3.0), (3.0, 1.0), (3.0, 2.0), (5.0, 1.0)]:
        v, w, _ = C.solve(beta, [(alpha, 1.0)])
        mu = C.mobility(v, w, beta, [(alpha, 1.0)])
        mu_q = C.mobility_quad(v, w, beta, [(alpha, 1.0)])
        Om = np.array([0.02, 0.04, 0.06])
        G = -C.chi_direct(Om, v, w, beta, [(alpha, 1.0)]).imag
        G0 = np.polyval(np.polyfit(Om ** 2, G, 1), 0.0)                  # extrapolate in Omega^2
        Gc = C.gamma_contour(Om, v, w, beta, [(alpha, 1.0)])
        Ow = np.linspace(0.02, 40, 2000)
        chi = C.chi_direct(Ow, v, w, beta, [(alpha, 1.0)])
        resig = (-chi.imag) / ((Ow - chi.real) ** 2 + chi.imag ** 2)
        fsum = util.trapz(resig, Ow)          # tail beyond Omega = 40 (~1/Omega^2) neglected
        out.append(dict(alpha=alpha, beta=beta, mu_series=mu, mu_contour_quadrature=mu_q, mu_direct=1 / G0,
                        rel_diff=abs(mu * G0 - 1), gamma_rel_diff_low_freq=float(np.max(np.abs(Gc / G - 1))),
                        fsum=fsum, fsum_target=np.pi / 2))
    return out


def diagnostics(d):
    res = d["results"]
    diag = {}
    # (i) low-T free energy against the T = 0 solution plus the free-energy of the trial's centre of mass:
    #     F_var(T) = E_0 - (3T/2) ln(v^2/w^2) + O(e^{-beta})  (heavier trial mass -> more thermal states)
    dT = []
    for r in res:
        T, v, w, F, mu = r["rows"][0]
        v0, w0, E0 = r["T0"][:3]
        dT.append(abs(F - (E0 - 1.5 * T * np.log(v0 * v0 / (w0 * w0)))))
    diag["lowestT_vs_T0_corrected_max_abs"] = max(dT)
    diag["lowest_T"] = res[0]["rows"][0][0]
    # (ii) the low-T mobility asymptote mu ~ (3/(4 alpha beta)) (w/v)^3 e^R e^beta, valid for beta >> R
    ratio = []
    for r in res:
        for T, v, w, F, mu in r["rows"]:
            b = 1 / T; R = (v * v - w * w) / (w * w * v)
            if b > 8 * max(R, 1.0):
                ratio.append(mu / (3 / (4 * r["alpha"] * b) * (w / v) ** 3 * np.exp(R) * np.exp(b)))
    diag["lowT_mobility_over_asymptote_beta_gt_8R"] = dict(n=len(ratio), min=min(ratio), max=max(ratio))
    diag["all_mobilities_positive"] = bool(all(row[4] > 0 for r in res for row in r["rows"]))
    # (iii) monotonicity: F_var increases (less negative) with T? (polaronic part need not) -> report v>w
    diag["all_v_gt_w"] = bool(all(row[1] > row[2] for r in res for row in r["rows"]))
    diag.update(_weak_strong())
    T0 = np.array(d["T0"]); dmc = np.loadtxt(DMC, delimiter=",", comments="#")
    Ef = np.interp(dmc[:, 0], T0[:, 0], T0[:, 3]); Mf = np.interp(dmc[:, 0], T0[:, 0], T0[:, 4])
    diag["feynman_minus_diagmc_energy"] = {f"{a:g}": [float(e), float(e / abs(x))] for a, e, x in zip(dmc[:, 0], Ef - dmc[:, 1], dmc[:, 1])}
    diag["feynman_over_diagmc_mass"] = {f"{a:g}": float(mf / m) for a, mf, m in zip(dmc[:, 0], Mf, dmc[:, 3]) if m > 0}
    diag["bound_above_diagmc_everywhere"] = bool(np.all(Ef - dmc[:, 1] > -2 * dmc[:, 2]))
    diag["contour_vs_direct"] = _contour_vs_direct()
    return diag


def plot(d, diag):
    plt = util.style(); Cc = util.C
    # ---------------- my_T0.pdf: T = 0 solution with DiagMC (Hahn et al. 2018)
    T0 = np.array(d["T0"]); al, v, w, E, M = T0.T
    dmc = np.loadtxt(DMC, delimiter=",", comments="#")
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.8))
    a = ax[0, 0]
    a.plot(al, -E / al, color=Cc[0], label="Feynman variational")
    a.plot(al, 1 + al / 81, "--", color=Cc[1], label=r"weak: $1+\alpha/81$")
    s_ = al > 5
    a.plot(al[s_], al[s_] / (3 * np.pi) + (3 * np.log(2) + 0.75) / al[s_], ":", color=Cc[2], label=r"strong: $\alpha/3\pi+2.83/\alpha$")
    a.errorbar(dmc[:, 0], -dmc[:, 1] / dmc[:, 0], dmc[:, 2] / dmc[:, 0], fmt="k*", ms=5, label="DiagMC")
    a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$-E/(\alpha\hbar\omega_0)$"); a.legend()
    a.set_title("(a) ground-state energy", fontsize=9)
    a = ax[0, 1]
    a.plot(al, v, color=Cc[0], label=r"$v$"); a.plot(al, w, color=Cc[1], label=r"$w$")
    a.axhline(3, ls=":", c="gray"); a.axhline(1, ls=":", c="gray")
    a.set_yscale("log"); a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"frequency ($\omega_0$)"); a.legend()
    a.set_title("(b) variational parameters", fontsize=9)
    a = ax[1, 0]
    a.plot(al, M, color=Cc[0], label="Feynman mass"); a.plot(al, v ** 2 / w ** 2, "--", color=Cc[1], label=r"$M_0=v^2/w^2$")
    a.plot(al[al > 6], 202 * (al[al > 6] / 10) ** 4, ":", color=Cc[2], label=r"$202(\alpha/10)^4$")
    a.plot(al[al < 4], 1 + al[al < 4] / 6, ":", color=Cc[3], label=r"$1+\alpha/6$")
    m = dmc[:, 3] > 0
    a.errorbar(dmc[m, 0], dmc[m, 3], dmc[m, 4], fmt="k*", ms=5, label="DiagMC")
    a.set_yscale("log"); a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$M/m_0$"); a.legend()
    a.set_title("(c) effective mass", fontsize=9)
    a = ax[1, 1]
    R = np.sqrt(3 * v / (2 * (v ** 2 - w ** 2)))
    a.plot(al, R, color=Cc[0], label=r"radius $R/r_0$"); a.plot(al, v ** 2 - w ** 2, color=Cc[1], label=r"spring $\kappa/(m_0\omega_0^2)$")
    a.set_yscale("log"); a.set_xlabel(r"$\alpha$"); a.legend(); a.set_title("(d) size and stiffness", fontsize=9)
    plt.tight_layout(); plt.savefig(util.FIGS + "/my_T0.pdf"); plt.close()
    # ---------------- my_mobility.pdf: dense FHIP mobility curves
    fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.1))
    for i, r in enumerate(sorted(d["mobility"], key=lambda r: r["alpha"])):
        R_ = np.array(r["rows"]); T, vv, ww, mu = R_.T; b = 1 / T
        RR = (vv ** 2 - ww ** 2) / (ww ** 2 * vv)
        lt = 3 / (4 * r["alpha"] * b) * (ww / vv) ** 3 * np.exp(RR) * np.exp(b)
        ax.plot(T, mu, color=Cc[i], label=fr"$\alpha={r['alpha']:g}$")
        ax.plot(T[T < 0.5], lt[T < 0.5], ":", color=Cc[i])
    T = np.array(PARAMS["mob_T"]); t = T[T > 4]
    ax.plot(t, 3 * np.sqrt(np.pi) / 8 * t ** -0.5, "--", color="gray", lw=0.9, label=r"$\propto T^{-1/2}$ ($\alpha=1$, $v{=}w$)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$k_BT/\hbar\omega_0$"); ax.set_ylabel(r"$\mu$ ($e/m_0\omega_0$)")
    ax.legend(); ax.set_ylim(1e-2, 1e4); plt.tight_layout(); plt.savefig(util.FIGS + "/my_mobility.pdf"); plt.close()
