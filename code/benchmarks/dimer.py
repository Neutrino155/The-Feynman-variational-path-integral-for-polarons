"""Many-electron benchmark: half-filled spin-1/2 Holstein dimer, exact grand potential against the
deterministic (convex, static Hartree) phonon-side bound over coupling and temperature; the sampled
Gaussian bounds at beta*omega_0 = 4 come from code/new_figures/dimer_bound_beta4.csv.

Outputs: figs/fig_manypolaron_bound.pdf (paper Fig. in Sec. 14.4), code/data/bench_dimer.json, code/data/diagnostics/bench_dimer.json
"""
import numpy as np
from scipy.optimize import minimize
from pvpi import util, exact as X

PARAMS = dict(betas=[1.0, 2.0, 4.0, 10.0, 25.0], g=list(np.round(np.linspace(0.05, 2.0, 40), 4)), nph=60,
              sampled_betas=[4.0, 10.0], sampled_g=list(np.round(np.arange(0.1, 1.61, 0.05), 3)),
              ns_opt=2000, ns_eval=200000, L=128)


def deterministic(beta, g, J=1.0, w0=1.0):
    mu = -2 * g * g / w0
    Fph = 2 * np.log(2 * np.sinh(beta * w0 / 2)) / beta

    def f(p):
        s, a = p
        r = np.sqrt(g ** 2 * a ** 2 + J ** 2)
        e = np.array([g * s - mu - r, g * s - mu + r])
        return Fph + 0.5 * w0 * (s * s + a * a) - 2 / beta * np.logaddexp(0, -beta * e).sum()
    return min(minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-11, fatol=1e-14)).fun
               for x0 in [(-2 * g, 0.0), (-2 * g, 1.5 * g), (-g, 0.3), (-2 * g, 3 * g)])


def _point(args):
    beta, g = args
    ex = X.dimer_grand(beta, g, nph=PARAMS["nph"]); ex2 = X.dimer_grand(beta, g, nph=PARAMS["nph"] - 15)
    return dict(beta=beta, g=g, exact=ex, exact_cutoff_change=abs(ex - ex2), det=deterministic(beta, g))


def _sampled(args):
    """Sampled phonon-side bound (Gaussian phonon trial, and with symmetry restoration), best of two starts.
    Optimised on ns_opt fixed paths, evaluated on ns_eval independent paths (no optimisation bias)."""
    import mcb2, mcb3
    beta, g, kind = args
    mu = -2 * g * g; P = PARAMS
    opt = mcb2.optimise if kind == "gauss" else mcb3.optimise_sym
    best = None
    for a0 in (0.3, np.sqrt(2) * g):
        out = opt(beta, 1.0, 1.0, g, mu, [-2 * g, 0.0, a0, 1.0, 0.0], L=P["L"], ns_opt=P["ns_opt"], ns_eval=P["ns_eval"])
        x, (v, e) = out[0], out[1]
        if best is None or v < best[1]:
            best = (list(x), v, e)
    return dict(beta=beta, g=g, kind=kind, params=best[0], bound=best[1], err=best[2])


def compute():
    pts = util.pmap(_point, [(b, g) for b in PARAMS["betas"] for g in PARAMS["g"]])
    jobs = [(b, g, k) for b in PARAMS["sampled_betas"] for g in PARAMS["sampled_g"] for k in ("gauss", "sym")]
    jobs.sort(key=lambda j: -j[1])
    samp = util.pmap(_sampled, jobs)
    for q in samp:
        q["exact"] = X.dimer_grand(q["beta"], q["g"], nph=PARAMS["nph"])
        q["det"] = deterministic(q["beta"], q["g"])
    return dict(points=pts, sampled=samp)


def diagnostics(d):
    out = {"sampled": {}}
    for b in PARAMS["sampled_betas"]:
        for k in ("gauss", "sym"):
            Q = [q for q in d["sampled"] if q["beta"] == b and q["kind"] == k]
            z = [(q["bound"] - q["exact"]) / q["err"] for q in Q]
            out["sampled"][f"{b}_{k}"] = dict(min_gap_in_sigma=float(min(z)), max_gap=float(max(q["bound"] - q["exact"] for q in Q)),
                                              max_err=float(max(q["err"] for q in Q)), violations_beyond_3sigma=int(sum(x < -3 for x in z)))
    for b in PARAMS["betas"]:
        P = [p for p in d["points"] if p["beta"] == b]
        gap = np.array([p["det"] - p["exact"] for p in P])
        out[str(b)] = dict(min_gap=float(gap.min()), max_gap=float(gap.max()),
                           g_at_max=P[int(np.argmax(gap))]["g"],
                           max_cutoff_change=max(p["exact_cutoff_change"] for p in P),
                           bound_holds=bool(gap.min() > -1e-9))
    return out


def plot(d, diag):
    """Paper figure fig:mpdimer (Sec. 14.4): figs/fig_manypolaron_bound.pdf."""
    plt = util.style()
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    gg = np.linspace(0.0, 1.7, 69)
    S = lambda b, k: sorted([q for q in d["sampled"] if q["beta"] == b and q["kind"] == k], key=lambda q: q["g"])
    # (a) grand potential at beta omega_0 = 4
    P4 = sorted([p for p in d["points"] if p["beta"] == 4.0], key=lambda p: p["g"])
    ga = np.array([p["g"] for p in P4]); m = ga <= 1.7
    ax[0].plot(ga[m], np.array([p["exact"] for p in P4])[m], "k-", label="exact (ED)")
    ax[0].plot(ga[m], np.array([p["det"] for p in P4])[m], "-", color="C2", lw=1.1, label="deterministic 1D bound")
    for k, c, lab, mk in (("gauss", "C0", "Gaussian phonon trial", "o"), ("sym", "C3", "symmetry-restored", "s")):
        Q = S(4.0, k)
        g = np.array([q["g"] for q in Q]); v = np.array([q["bound"] for q in Q]); e = np.array([q["err"] for q in Q])
        ax[0].fill_between(g, v - 2 * e, v + 2 * e, color=c, alpha=0.25, lw=0)
        ax[0].plot(g, v, "-", color=c, lw=1.0, label=lab)
    ax[0].set_xlabel(r"$g/\omega_0$"); ax[0].set_ylabel(r"$\Omega/\hbar\omega_0$")
    ax[0].set_title(r"(a) grand potential, $\beta\omega_0=4$", fontsize=8.5, loc="left")
    ax[0].legend(frameon=False, fontsize=6.5, loc="lower right")
    # (b) gaps of the sampled bounds at two temperatures
    for b, ls in ((4.0, "-"), (10.0, "--")):
        for k, c in (("gauss", "C0"), ("sym", "C3")):
            Q = S(b, k)
            g = np.array([q["g"] for q in Q]); gap = np.array([q["bound"] - q["exact"] for q in Q]); e = np.array([q["err"] for q in Q])
            ax[1].fill_between(g, np.maximum(gap - 2 * e, 1e-5), gap + 2 * e, color=c, alpha=0.2, lw=0)
            ax[1].plot(g, np.maximum(gap, 1e-5), ls, color=c, lw=1.1)
        ax[1].axhline(np.log(2) / b, ls=":", color="gray", lw=0.8)
    ax[1].text(0.12, np.log(2) / 4 * 1.25, r"$\ln2/\beta$", color="gray", fontsize=7)
    ax[1].plot([], [], "k-", lw=1, label=r"$\beta\omega_0=4$"); ax[1].plot([], [], "k--", lw=1, label=r"$\beta\omega_0=10$")
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, 1.0); ax[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    ax[1].set_xlabel(r"$g/\omega_0$"); ax[1].set_ylabel(r"$\Omega_{\rm bound}-\Omega_{\rm exact}$")
    ax[1].set_title("(b) gap of the sampled bounds", fontsize=8.5, loc="left")
    # (c) deterministic bound over temperature
    for b, c in zip(PARAMS["betas"], ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]):
        P = sorted([p for p in d["points"] if p["beta"] == b], key=lambda p: p["g"])
        g = np.array([p["g"] for p in P]); gap = np.array([p["det"] - p["exact"] for p in P])
        ax[2].semilogy(g, gap, "-", color=c, label=fr"$\beta\omega_0={b:g}$")
    ax[2].set_ylim(5e-4, 3); ax[2].legend(frameon=False, fontsize=6.5, loc="lower right")
    ax[2].set_xlabel(r"$g/\omega_0$"); ax[2].set_ylabel(r"$\Omega_{\rm det}-\Omega_{\rm exact}$")
    ax[2].set_title("(c) deterministic bound", fontsize=8.5, loc="left")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(util.FIGS + "/fig_manypolaron_bound.pdf")
