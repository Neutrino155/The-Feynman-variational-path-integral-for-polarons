"""Phonon-side bound on the half-filled Holstein dimer, with the deterministic (convex) 1D bound.

Figure: figs/fig_manypolaron_bound.pdf  (Sec. 14.4)

* exact grand potential: exact diagonalisation (code/open_problems/ed.py)
* sampled bound with a Gaussian phonon trial and with symmetry restoration:
  dimer_bound_beta4.csv (from code/open_problems/mcb2.py, mcb3.py)
* deterministic bound: by total positivity ln det(1+B[x]) is convex in the phonon path on an open
  chain, so E_Q ln det(1+B) >= ln det(1+B[E_Q x]); with a static mean this is the time-independent
  Hartree functional minimised in code/open_problems/part2/mfdimer.py (function mf).

Run from this folder:  python fig_dimer_bound.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "open_problems"))
sys.path.insert(0, os.path.join(HERE, "..", "open_problems", "part2"))
from ed import exact_grand        # noqa: E402
from style_new import apply_style, OUT  # noqa: E402

BETA = 4.0


def deterministic_bound(beta, t, w0, g, mu):
    """Static-mean (Hartree) version of the phonon-side bound; same as part2/mfdimer.py:mf."""
    from scipy.optimize import minimize
    Fph = 2 * np.log(2 * np.sinh(beta * w0 / 2)) / beta

    def f(p):
        s, a = p
        r = np.sqrt(g ** 2 * a ** 2 + t ** 2)
        e = np.array([g * s - mu - r, g * s - mu + r])
        return Fph + 0.5 * w0 * (s * s + a * a) - 2 / beta * np.logaddexp(0, -beta * e).sum()
    starts = [(-2 * g, 0.0), (-2 * g, 1.5 * g), (-g, 0.3)]
    return min(minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13)).fun
               for x0 in starts)


def main():
    apply_style()
    D = np.loadtxt(os.path.join(HERE, "dimer_bound_beta4.csv"), delimiter=",", comments="#")
    g, ex_pts, Gs, eG, Ss, eS = D.T
    gg = np.linspace(0, 1.6, 41)
    ex = np.array([exact_grand(BETA, 1, 1, x, -2 * x * x)[0] for x in gg])
    det = np.array([deterministic_bound(BETA, 1, 1, x, -2 * x * x) for x in gg])
    det_pts = np.array([deterministic_bound(BETA, 1, 1, x, -2 * x * x) for x in g])
    for x, d, e in zip(g, det_pts, ex_pts):
        print(f"g={x}: deterministic bound - exact = {d - e:.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(gg, ex, "k-", label="exact (ED)")
    ax[0].plot(gg, det, "-", color="C2", lw=1.1, label="deterministic 1D bound")
    ax[0].errorbar(g, Gs, eG, fmt="o", mfc="none", color="C0", label="Gaussian phonon trial")
    ax[0].errorbar(g, Ss, eS, fmt="s", ms=3.5, color="C3", label="symmetry-restored")
    ax[0].set_xlabel(r"$g/\omega_0$"); ax[0].set_ylabel(r"$\Omega/\hbar\omega_0$")
    ax[0].legend(frameon=False, fontsize=7); ax[0].set_title(r"(a) grand potential, $\beta\omega_0=4$", fontsize=9)
    m = gg > 0.05
    ax[1].plot(gg[m], (det - ex)[m], "-", color="C2", lw=1.1)
    ax[1].errorbar(g, Gs - ex_pts, eG, fmt="o", mfc="none", color="C0")
    ax[1].errorbar(g, Ss - ex_pts, eS, fmt="s", ms=3.5, color="C3")
    ax[1].axhline(np.log(2) / BETA, ls=":", color="gray")
    ax[1].text(0.05, np.log(2) / BETA * 1.15, r"$\ln 2/\beta$", color="gray", fontsize=8)
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-4, 0.8)
    ax[1].set_xlabel(r"$g/\omega_0$"); ax[1].set_ylabel(r"$\Omega_{\rm bound}-\Omega_{\rm exact}$")
    ax[1].set_title("(b) gap of the bound", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_manypolaron_bound.pdf"))
    print("wrote", os.path.join(OUT, "fig_manypolaron_bound.pdf"))


if __name__ == "__main__":
    main()
