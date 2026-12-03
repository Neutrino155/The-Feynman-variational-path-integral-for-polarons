"""Lattice benchmark: jump-process bounds for the 1D tight-binding Holstein model against exact
diagonalisation, over coupling alpha_H and adiabaticity gamma = hbar omega_0 / J, with ED convergence
diagnostics (ring size N and phonon cutoff M).

Outputs: figs/lat_ed.pdf and figs/lat_energy.pdf (paper Figs. in Secs. 10.7-10.8), code/data/bench_lattice.json, code/data/diagnostics/bench_lattice.json
"""
import numpy as np
from pvpi import util, lattice as L, exact as X

GAMMAS = [0.5, 1.0, 2.0]
AMAX = {0.5: 2.0, 1.0: 4.0, 2.0: 4.0}        # keep g^2 = 2 alpha_H/gamma <= 8 for converged ED
PARAMS = dict(gammas=GAMMAS, amax=AMAX, n_alpha=16, dmax=6.0e6, version=4,
              dense=dict(n1=list(np.round(np.linspace(0.05, 4.2, 84), 4)), n3=list(np.round(np.linspace(0.075, 3.0, 40), 4))))


def _dense(args):
    """Both trials at gamma = 1 in n dimensions; memory walk started from Trial I and from strong-coupling seeds."""
    alpha, n = args
    Jp, E1 = L.solve_T1(alpha, 1.0, n)
    best = None
    from scipy.optimize import minimize
    seeds = [np.log([max(Jp, 1e-6)] * 3 + [1.0]), np.log([0.3, 3.0, 0.1, 1e-3]), np.log([1.0, 1.0, 1.0, 1.0]),
             np.log([max(Jp, 1e-6), 10 * max(Jp, 1e-6), 0.3 * max(Jp, 1e-6), 0.03])]
    for p0 in seeds:
        r = minimize(lambda p: L.E_mem_safe(p, alpha, 1.0, n), p0, method="Nelder-Mead",
                     options=dict(xatol=1e-8, fatol=1e-11, maxiter=4000 if n == 1 else 1500, maxfev=4000 if n == 1 else 1500))
        if best is None or r.fun < best.fun:
            best = r
    return dict(alpha=alpha, n=n, E_T1=E1, Jp=Jp, E_mem=best.fun, mem_rates=list(np.exp(best.x)),
                E_pt2=L.second_order_n(alpha, 1.0, n), E_sc=L.strong_coupling_n(alpha, 1.0, n))


def _ed_settings(alpha, gamma):
    g2 = 2 * alpha / gamma
    M = int(np.ceil(2.2 * g2 + 8))
    S = [(6, M), (6, M + 4), (8, M), (10, M)]       # same cutoff on every ring; extra cutoff check at N = 6
    return [(N, m) for N, m in S if X.dim(N, m) <= PARAMS["dmax"]] or [(6, M)]


def _point(args):
    alpha, gamma = args
    Jp, E1 = L.solve_T1(alpha, gamma, 1)
    rates, E3 = L.solve_mem(alpha, gamma, 1, Jp)
    eds = {f"{N},{M}": X.holstein_ring(N, M, alpha, gamma) for N, M in _ed_settings(alpha, gamma)}
    return dict(alpha=alpha, gamma=gamma, E_T1=E1, Jp=Jp, E_mem=E3, mem_rates=list(rates),
                E_pt2=L.second_order(alpha, gamma), E_sc=L.strong_coupling(alpha, gamma), ed=eds)


def compute():
    dense = util.pmap(_dense, [(a, 3) for a in PARAMS["dense"]["n3"]] + [(a, 1) for a in PARAMS["dense"]["n1"]])
    pts = [(float(a), g) for g in GAMMAS for a in np.linspace(AMAX[g] / PARAMS["n_alpha"], AMAX[g], PARAMS["n_alpha"])]
    pts.sort(key=lambda p: -p[0] / p[1])         # heaviest ED first for load balance
    return dict(points=util.pmap(_point, pts), dense=dense)


def _best_ed(p):
    """Reference = largest ring available (largest cutoff for it); uncertainty = max(finite-size change
    between the two largest rings, cutoff change at N = 6)."""
    E = {tuple(map(int, k.split(","))): v for k, v in p["ed"].items()}
    Ns = sorted({N for N, _ in E})
    best = lambda N: E[(N, max(M for n, M in E if n == N))]
    ref = best(Ns[-1])
    fs = abs(best(Ns[-1]) - best(Ns[-2])) if len(Ns) > 1 else float("nan")
    cut = [abs(E[(6, M2)] - E[(6, M1)]) for (n1, M1) in E for (n2, M2) in E if n1 == n2 == 6 and M2 > M1]
    unc = np.nanmax([fs] + cut) if (cut or np.isfinite(fs)) else float("nan")
    return ref, unc


def diagnostics(d):
    diag = dict(per_gamma={})
    for g in GAMMAS:
        P = sorted([p for p in d["points"] if p["gamma"] == g], key=lambda p: p["alpha"])
        err1, err3, spread, viol = [], [], [], 0
        for p in P:
            e, s = _best_ed(p)
            eb = abs(e + 2 / g)                      # binding energy below the band bottom -2J
            err1.append((p["E_T1"] - e) / eb); err3.append((p["E_mem"] - e) / eb); spread.append(s / eb)
            viol += int(p["E_T1"] < e - 2 * (s if np.isfinite(s) else 0)) + int(p["E_mem"] < e - 2 * (s if np.isfinite(s) else 0))
        i1, i3 = int(np.argmax(err1)), int(np.argmax(err3))
        diag["per_gamma"][str(g)] = dict(
            max_rel_err_T1=err1[i1], at_alpha_T1=P[i1]["alpha"], max_rel_err_mem=err3[i3], at_alpha_mem=P[i3]["alpha"],
            mean_rel_err_mem=float(np.mean(err3)), max_ed_rel_uncertainty=float(np.nanmax(spread)),
            bound_violations_beyond_2_spread=viol)
    return diag


def plot(d, diag):
    plt = util.style()
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.6), sharex="col")
    for j, g in enumerate(GAMMAS):
        P = sorted([p for p in d["points"] if p["gamma"] == g], key=lambda p: p["alpha"])
        a = np.array([p["alpha"] for p in P]); e = np.array([_best_ed(p)[0] for p in P])
        aa = np.linspace(0.02, AMAX[g], 200)
        ax[0, j].plot(aa, (L.second_order(aa, g) + 2 / g) / aa, "--", color="C2", lw=1, label="2nd-order PT")
        sc = (L.strong_coupling(aa, g) + 2 / g) / aa
        m = (aa > 0.35 * AMAX[g]) & (L.strong_coupling(aa, g) < L.second_order(aa, g))
        ax[0, j].plot(aa[m], sc[m], ":", color="C3", lw=1.4, label="strong-coupling PT")
        ax[0, j].plot(a, (np.array([p["E_T1"] for p in P]) + 2 / g) / a, "-", color="C0", label="renormalised walk")
        ax[0, j].plot(a, (np.array([p["E_mem"] for p in P]) + 2 / g) / a, "-", color="C1", label="memory walk")
        ax[0, j].plot(a, (e + 2 / g) / a, "k*", ms=5, label="ED")
        ax[0, j].set_title(fr"$\gamma=\hbar\omega_0/J={g:g}$", fontsize=9)
        lo, hi = ((e + 2 / g) / a).min(), ((e + 2 / g) / a).max()
        ax[0, j].set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
        eb = np.abs(e + 2 / g)
        r1 = (np.array([p["E_T1"] for p in P]) - e) / eb; r3 = (np.array([p["E_mem"] for p in P]) - e) / eb
        sp = np.array([_best_ed(p)[1] for p in P]) / eb
        ax[1, j].semilogy(a, np.maximum(r1, 1e-6), "o-", ms=3, color="C0")
        ax[1, j].semilogy(a, np.maximum(r3, 1e-6), "s-", ms=3, color="C1")
        ax[1, j].semilogy(a, np.maximum(sp, 1e-7), "k:", lw=1, label="ED spread")
        ax[1, j].set_ylim(1e-6, 0.5); ax[1, j].set_xlabel(r"$\alpha_H$")
    ax[0, 0].set_ylabel(r"$(E+2J)/\alpha_H$ ($\hbar\omega_0$)"); ax[1, 0].set_ylabel(r"$(E_{\rm bound}-E_{\rm ED})/|E_{\rm ED}+2J|$")
    h, l = ax[0, 0].get_legend_handles_labels(); h2, l2 = ax[1, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(h + h2, l + ["ED uncertainty" for _ in l2], loc="lower center", ncol=6, frameon=False, fontsize=7)
    fig.savefig(util.FIGS + "/lat_ed.pdf")
    plot_energy(d)


def plot_energy(d):
    """Paper figure fig:latenergy (Sec. 10.7): dense bounds in 1D and 3D at gamma = 1, ED in 1D."""
    plt = util.style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for j, n in enumerate((1, 3)):
        D = sorted([q for q in d["dense"] if q["n"] == n], key=lambda q: q["alpha"])
        a = np.array([q["alpha"] for q in D]); J2 = 2 * n
        f = lambda key: (np.array([q[key] for q in D]) + J2) / a
        ax[j].plot(a, f("E_pt2"), "--", color="C2", lw=1, label="2nd-order PT")
        sc = f("E_sc"); m = (a > 0.3 * a.max()) & (sc < f("E_pt2"))
        ax[j].plot(a[m], sc[m], ":", color="C3", lw=1.5, label=r"strong-coupling PT")
        ax[j].plot(a, f("E_T1"), "-", color="C0", label="renormalised walk")
        ax[j].plot(a, f("E_mem"), "-", color="C1", label="memory walk")
        if n == 1:
            P = sorted([p for p in d["points"] if p["gamma"] == 1.0], key=lambda p: p["alpha"])
            ae = np.array([p["alpha"] for p in P]); e = np.array([_best_ed(p)[0] for p in P])
            ax[j].plot(ae, (e + 2) / ae, "k*", ms=5, label="ED")
        lo = min(f("E_mem").min(), f("E_T1").min())
        ax[j].set_ylim(lo - 0.08 * abs(lo), max(f("E_pt2").max(), -0.85 if n == 1 else -0.95) + 0.05)
        ax[j].set_xlabel(r"$\alpha_H$"); ax[j].set_ylabel(r"$(E+2nJ)/\alpha_H$ ($\hbar\omega_0$)")
        ax[j].set_title(f"({'ab'[j]}) {n}D, " + r"$\gamma=1$", fontsize=8.5, loc="left")
    ax[0].legend(frameon=False, fontsize=6.8, loc="lower left")
    fig.tight_layout(); fig.savefig(util.FIGS + "/lat_energy.pdf")
