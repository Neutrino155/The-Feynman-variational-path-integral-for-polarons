"""Continued (real-time) spectral weights of the reversible walk and the memory walk.

Figure: figs/walk_spectra.pdf  (Sec. 10.9, "A reversible memory walk")

For a Markov-additive trial the imaginary-time characteristic function is
    phi(q,u) = pi^T exp(u M(q)) 1 = sum_m c_m(q) exp(-nu_m(q) u),
and its continuation u -> it has transitions at nu_m(q) with weights c_m(q).
For the reversible walk (detailed balance on the joint (X,s) space) every
nu_m is real and non-negative and every c_m >= 0 (Proposition 10.1); for the
directional memory walk this is not guaranteed.

Both trials are optimised for the 1D Holstein model at gamma=1 (J=omega_0=1)
with the routines of code/open_problems (walks.py, tether2.py), at alpha_H=1
and 2.  Optimised parameters are cached in walk_params.json.

Run from this folder:  python fig_walk_spectra.py
"""
import os, sys, json
import numpy as np
import numpy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "open_problems"))
from walks import memwalk, opt, stat          # noqa: E402
from tether2 import tether2, build            # noqa: E402
from style_new import apply_style, OUT        # noqa: E402

CACHE = os.path.join(HERE, "walk_params.json")


def memM(p):
    """Generator M(q) of the 1D memory walk (states 0, +, -) and its stationary law."""
    l0, lb, lf, ka = np.exp(np.clip(p, -12, 6))

    def M(q):
        e, em = np.exp(1j * q), np.exp(-1j * q)
        A = np.zeros((3, 3), complex)
        A[0, 1] = l0 * e; A[0, 2] = l0 * em; A[0, 0] = -2 * l0
        A[1, 0] = lb * em + ka; A[1, 1] = lf * e - (lb + lf + ka)
        A[2, 0] = lb * e + ka; A[2, 2] = lf * em - (lb + lf + ka)
        return A
    return M, stat(np.real(M(0.0)))


def modes(M, pi, q):
    """Rates nu_m(q) (eigenvalues of -M(q)) and weights c_m(q)."""
    A = M(q)
    w, R = la.eig(A)
    L = la.inv(R)
    c = (pi @ R) * (L @ np.ones(A.shape[0]))
    return -w, c


def optimise():
    if os.path.exists(CACHE):
        return json.load(open(CACHE))
    out = {}
    for aH in (1.0, 2.0):
        g2 = 2 * aH
        rm = opt(memwalk, [[0, 0, 0, 0], [-2, 2, -2, -6], [-3, 3, -3, -10]], g2)
        rt = opt(tether2, [[0, 0, 0, -12, -25], [0, 1, 0, -1, 0], [2, 6, -3, -8, 8],
                           [2, 9, -6, -10, 14], [1, 3, -1, -3, 2], [0.5, 2, 0, 0, -1]], g2)
        out[str(aH)] = dict(mem=list(rm.x), Emem=rm.fun, rev=list(rt.x), Erev=rt.fun)
        print(f"alpha_H={aH}: memory walk E={rm.fun:.5f}, reversible walk E={rt.fun:.5f}", flush=True)
    json.dump(out, open(CACHE, "w"), indent=1)
    return out


def main():
    apply_style()
    P = optimise()
    qs = np.linspace(-np.pi, np.pi, 121)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.3), sharex=True)
    for i, aH in enumerate(("1.0", "2.0")):
        for j, (name, (M, pi)) in enumerate([("reversible walk", build(P[aH]["rev"])[:2]),
                                             ("memory walk", memM(P[aH]["mem"]))]):
            ax = axes[i, j]
            Q, NU, C = [], [], []
            negw = 0.0
            for q in qs:
                nu, c = modes(M, pi, q)
                keep = np.abs(nu) < 12
                Q += [q] * keep.sum(); NU += list(nu[keep].real); C += list(c[keep].real)
                negw += np.minimum(c.real, 0).sum() / len(qs)
            Q, NU, C = np.array(Q), np.array(NU), np.array(C)
            pos, neg = C > 1e-3, C < -1e-3
            ax.scatter(Q[pos], NU[pos], s=2 + 30 * C[pos], color="C0", edgecolors="none",
                       label=r"$c_m>0$" if (i, j) == (0, 0) else None)
            ax.scatter(Q[neg], NU[neg], s=2 + 30 * np.abs(C[neg]), color="C3", edgecolors="none",
                       label=r"$c_m<0$" if (i, j) == (0, 0) else None)
            ax.set_ylim(-0.3, 8)
            ax.set_title(fr"({'abcd'[2 * i + j]}) {name}, $\alpha_H={float(aH):g}$", fontsize=9)
            ax.text(0.03, 0.95, "negative weight %.3f" % abs(negw) if negw < -5e-4 else "all weights $\\geq0$",
                    transform=ax.transAxes, fontsize=7.5, va="top")
            if i == 1:
                ax.set_xlabel(r"$q$")
                ax.set_xticks([-np.pi, 0, np.pi]); ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
            if j == 0:
                ax.set_ylabel(r"$\nu_m(q)/\omega_0$")
    axes[1, 0].scatter([], [], s=12, color="C0", label=r"$c_m(q)>0$")
    axes[1, 0].scatter([], [], s=12, color="C3", label=r"$c_m(q)<0$")
    axes[1, 0].legend(frameon=False, loc="center right", title="marker area $\\propto|c_m|$",
                      title_fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "walk_spectra.pdf"), bbox_inches="tight")
    print("wrote", os.path.join(OUT, "walk_spectra.pdf"))


if __name__ == "__main__":
    main()
