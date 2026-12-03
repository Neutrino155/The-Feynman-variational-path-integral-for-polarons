"""Many-electron benchmark: half-filled spin-1/2 Holstein dimer, exact grand potential against the
deterministic (convex, static Hartree) phonon-side bound over coupling and temperature; the sampled
Gaussian bounds at beta*omega_0 = 4 come from code/new_figures/dimer_bound_beta4.csv.

Outputs: figs/bench_dimer.pdf, code/data/bench_dimer.json, code/data/diagnostics/bench_dimer.json
"""
import numpy as np
from scipy.optimize import minimize
from pvpi import util, exact as X

PARAMS = dict(betas=[1.0, 2.0, 4.0, 10.0, 25.0], g=list(np.round(np.linspace(0.05, 2.0, 40), 4)), nph=60)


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


def compute():
    return dict(points=util.pmap(_point, [(b, g) for b in PARAMS["betas"] for g in PARAMS["g"]]))


def diagnostics(d):
    out = {}
    for b in PARAMS["betas"]:
        P = [p for p in d["points"] if p["beta"] == b]
        gap = np.array([p["det"] - p["exact"] for p in P])
        out[str(b)] = dict(min_gap=float(gap.min()), max_gap=float(gap.max()),
                           g_at_max=P[int(np.argmax(gap))]["g"],
                           max_cutoff_change=max(p["exact_cutoff_change"] for p in P),
                           bound_holds=bool(gap.min() > -1e-9))
    return out


def plot(d, diag):
    plt = util.style()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for b, c in zip(PARAMS["betas"], ["C0", "C1", "C2", "C3", "C4"]):
        P = [p for p in d["points"] if p["beta"] == b]
        g = np.array([p["g"] for p in P]); ex = np.array([p["exact"] for p in P]); de = np.array([p["det"] for p in P])
        ax[0].plot(g, ex, "-", color=c, label=fr"$\beta\omega_0={b:g}$"); ax[0].plot(g, de, "--", color=c, lw=1)
        ax[1].semilogy(g, de - ex, "-", color=c)
    ax[0].set_xlabel(r"$g/\omega_0$"); ax[0].set_ylabel(r"$\Omega/\hbar\omega_0$"); ax[0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.28))
    ax[0].set_title("(a) exact (solid), deterministic bound (dashed)", fontsize=8.5)
    ax[1].set_xlabel(r"$g/\omega_0$"); ax[1].set_ylabel(r"$\Omega_{\rm det}-\Omega_{\rm exact}$")
    ax[1].set_title("(b) gap of the deterministic bound", fontsize=8.5)
    fig.tight_layout(); fig.savefig(util.FIGS + "/bench_dimer.pdf")
