"""Continuum benchmark: Feynman/Osaka solution and FHIP mobility on a dense (alpha, T) grid,
with diagnostics against known limits and between independent evaluations.

Outputs: figs/bench_continuum.pdf, code/data/bench_continuum.json, code/data/diagnostics/bench_continuum.json
"""
import numpy as np
from pvpi import util, continuum as C

PARAMS = dict(alphas=list(np.round(np.arange(0.25, 12.01, 0.25), 3)),
              T=list(np.round(np.geomspace(0.04, 8.0, 36), 5)))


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
    return dict(results=res)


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
    diag["contour_vs_direct"] = _contour_vs_direct()
    return diag


def plot(d, diag):
    plt = util.style()
    res = d["results"]
    A = np.array([r["alpha"] for r in res]); T = np.array([row[0] for row in res[0]["rows"]])
    V = np.array([[row[1] for row in r["rows"]] for r in res])
    W = np.array([[row[2] for row in r["rows"]] for r in res])
    F = np.array([[row[3] for row in r["rows"]] for r in res])
    MU = np.array([[row[4] for row in r["rows"]] for r in res])
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
    for a, Z, lab, kw in [(ax[0, 0], F / A[:, None], r"$F_{\rm var}/\alpha$", {}),
                          (ax[0, 1], V * V / (W * W), r"trial mass $v^2/w^2$", dict(norm="log")),
                          (ax[1, 0], MU, r"$\mu_{\rm DC}$ ($e/m_0\omega_0$)", dict(norm="log"))]:
        import matplotlib.colors as mc
        norm = mc.LogNorm(vmin=max(Z.min(), 1e-3), vmax=Z.max()) if kw.get("norm") == "log" else None
        pc = a.pcolormesh(A, T, Z.T, shading="auto", norm=norm, cmap="viridis", edgecolors="none", rasterized=True)
        a.set_yscale("log"); a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$k_BT/\hbar\omega_0$")
        fig.colorbar(pc, ax=a, label=lab)
    a = ax[1, 1]
    for al, c in [(1.0, "C0"), (3.0, "C1"), (6.0, "C2"), (9.0, "C3")]:
        i = int(np.argmin(np.abs(A - al)))
        b = 1 / T; R = (V[i] ** 2 - W[i] ** 2) / (W[i] ** 2 * V[i])
        asym = 3 / (4 * al * b) * (W[i] / V[i]) ** 3 * np.exp(R) * np.exp(b)
        a.loglog(T, MU[i], "-", color=c, label=fr"$\alpha={al:g}$")
        a.loglog(T, asym, ":", color=c, lw=1)
    a.set_ylim(1e-2, 1e6); a.set_xlabel(r"$k_BT/\hbar\omega_0$"); a.set_ylabel(r"$\mu_{\rm DC}$")
    a.legend(frameon=False); a.set_title("FHIP mobility; dotted: low-$T$ asymptote", fontsize=8)
    for k, a in enumerate(ax.flat):
        t = a.get_title(); a.set_title("")
        a.set_title("(%s) %s" % ("abcd"[k], t), fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(util.FIGS + "/bench_continuum.pdf")
