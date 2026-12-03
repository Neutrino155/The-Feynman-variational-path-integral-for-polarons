"""Fröhlich polaron with a uniaxial (anisotropic) band: energy and masses against the mass ratio.

Figure: figs/anisotropy.pdf  (Sec. 5.8, "Anisotropic bands")

Units: hbar = omega_0 = m_perp = 1; m_par = r m_perp; alpha is defined with m_perp.
Model sum (T=0), with a = G_perp/2, b = G_par/2:
    sum_q |M_q|^2 exp(-a q_perp^2 - b q_z^2) = (sqrt2 alpha / 4 sqrt(pi)) * I(a,b),
    I(a,b) = int_0^inf ds / ((a+s) sqrt(b+s))      [ = 2/sqrt(a) when a=b ]
Consistent treatment: one Feynman trial per principal direction, G_i(u) = G_F(u; v_i, w_i) / m_i,
    E <= sum_i (v_i - w_i)^2 / (4 v_i) - (sqrt2 alpha / 4 sqrt(pi)) int_0^inf du e^{-u} I(G_perp/2, G_par/2),
minimised over (v_perp, w_perp, v_par, w_par); masses from the drifted bound,
    M_i = m_i + int_0^inf du u^2 e^{-u} sum_q |M_q|^2 q_i^2 exp(...).
Simple approximation of the text: isotropic Feynman solutions with alpha_perp = alpha and
alpha_par = alpha sqrt(r), combined as E = (2 E_perp + E_par)/3.
Weak coupling: exact second order (v_i = w_i), the uniaxial case of the generalised Fröhlich
model of Guster et al. (2021).  Strong coupling: Landau-Pekar functional with an anisotropic
Gaussian, an upper bound on the adiabatic solutions of Vasilchenko et al. (2022).

Run from this folder:  python fig_anisotropy.py   (about a minute)
"""
import os, sys, json
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style_new import apply_style, OUT   # noqa: E402

trapz = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)
PREF = np.sqrt(2) / (4 * np.sqrt(np.pi))
from scipy.special import roots_genlaguerre
ug, uw = roots_genlaguerre(120, -0.5)                  # int_0^inf u^{-1/2} e^{-u} g(u) du
uw = uw * np.sqrt(ug)                                   # -> weights for int_0^inf e^{-u} f(u) du
sg, sw = np.polynomial.legendre.leggauss(120)          # s = t/(1-t) on (0,1)


def I0(a, b):
    """int_0^inf ds / ((a+s) sqrt(b+s)), closed form."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = np.empty(np.broadcast(a, b).shape)
    pos, neg, eq = d > 1e-12 * a, d < -1e-12 * a, np.abs(d) <= 1e-12 * a
    out[pos] = 2 / np.sqrt(d[pos]) * np.arctan(np.sqrt(d[pos] / b[pos]))
    out[neg] = 2 / np.sqrt(-d[neg]) * np.arctanh(np.sqrt(-d[neg] / b[neg]))
    out[eq] = 2 / np.sqrt(a[eq])
    return out


def Iq(a, b, which):
    """Moments: sum_q |M|^2 q_i^2 e^{...} / PREF; 'par' -> -dI/db, 'perp' -> -dI/da / 2."""
    t = 0.5 * (sg + 1); s = t / (1 - t); ws = 0.5 * sw / (1 - t) ** 2
    a = np.asarray(a)[..., None]; b = np.asarray(b)[..., None]
    if which == "par":
        f = 0.5 / ((a + s) * (b + s) ** 1.5)
    else:
        f = 0.5 / ((a + s) ** 2 * np.sqrt(b + s))
    return (f * ws).sum(-1)


def GF(u, v, w):
    return (w / v) ** 2 * u + (v * v - w * w) / v ** 3 * (1 - np.exp(-v * u))


def energy(p, alpha, r):
    vp, wp, vz, wz = p
    if min(p) <= 0 or vp < wp or vz < wz:
        return 1e9
    Gp, Gz = GF(ug, vp, wp), GF(ug, vz, wz) / r
    trial = 2 * (vp - wp) ** 2 / (4 * vp) + (vz - wz) ** 2 / (4 * vz)
    return trial - alpha * PREF * (uw * I0(Gp / 2, Gz / 2)).sum()


def solve(alpha, r, x0):
    f = lambda q: energy(np.exp(q), alpha, r)
    best = None
    for start in (x0, np.log([3.4, 3.0, 3.4, 3.0]), np.log([alpha ** 2 / 4 + 4, 1.2] * 2)):
        res = minimize(f, start, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-12, maxiter=20000))
        if best is None or res.fun < best.fun:
            best = res
    return best.fun, best.x


def masses(p, alpha, r):
    vp, wp, vz, wz = np.exp(p)
    u = np.linspace(1e-6, 60, 6001)
    Gp, Gz = GF(u, vp, wp), GF(u, vz, wz) / r
    k = u ** 2 * np.exp(-u) * alpha * PREF
    Mz = r + trapz(k * Iq(Gp / 2, Gz / 2, "par"), u)
    Mp = 1 + trapz(k * Iq(Gp / 2, Gz / 2, "perp"), u)
    return Mp, Mz


def iso(alpha):
    """Isotropic Feynman energy at T=0."""
    best = min((minimize(lambda q: energy(np.exp([q[0], q[1], q[0], q[1]]), alpha, 1.0), x0,
                         method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13))
                for x0 in (np.log([3.4, 3.0]), np.log([alpha ** 2 / 4 + 4, 1.2]))), key=lambda r: r.fun)
    return best.fun


def weak(r):
    """Exact second order (free trial), per unit alpha."""
    return -PREF * (uw * I0(ug / 2, ug / (2 * r))).sum()


def pekar(r):
    """Landau-Pekar energy with an anisotropic Gaussian, per alpha^2 (alpha = 1)."""
    def E(p):
        sp, sz = np.exp(p)
        ke = 2 / (8 * sp ** 2) + 1 / (8 * r * sz ** 2)
        f = lambda t: (1 + 4 * sp ** 2 * t ** 2) ** -1 * (1 + 4 * sz ** 2 * t ** 2) ** -0.5
        inv_r = 2 / np.sqrt(np.pi) * quad(f, 0, np.inf, epsabs=1e-13, epsrel=1e-11)[0]
        return ke - inv_r / np.sqrt(2)
    return minimize(E, [0.0, 0.0], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-14)).fun


def main():
    apply_style()
    rs = np.geomspace(0.1, 10, 25)
    alphas = (1.0, 3.0, 6.0)
    cache = os.path.join(HERE, "anisotropy.json")
    if os.path.exists(cache):
        D = json.load(open(cache))
    else:
        D = {}
        for a in alphas:
            rows = []
            x0 = np.log([3.4, 3.0, 3.4, 3.0]) if a < 5 else np.log([a ** 2 / 4 + 4, 1.2] * 2)
            for r in rs:
                E, x = solve(a, r, x0); x0 = x
                Mp, Mz = masses(x, a, r)
                Ep, Ez = iso(a), iso(a * np.sqrt(r))
                rows.append([r, E, Mp, Mz, (2 * Ep + Ez) / 3])
                print(f"alpha={a} r={r:.3f} E={E:.5f} Mperp/mperp={Mp:.4f} Mpar/mpar={Mz / r:.4f}", flush=True)
            D[str(a)] = rows
        D["weak"] = [[r, weak(r)] for r in rs]
        D["pekar"] = [[r, pekar(r)] for r in rs]
        json.dump(D, open(cache, "w"), indent=1)

    W = np.array(D["weak"]); P = np.array(D["pekar"])
    w1 = np.interp(0, np.log(W[:, 0]), W[:, 1]); p1 = np.interp(0, np.log(P[:, 0]), P[:, 1])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, c in zip(alphas, ("C0", "C1", "C3")):
        R = np.array(D[str(a)])
        E1 = np.interp(0, np.log(R[:, 0]), R[:, 1])
        ax[0].plot(R[:, 0], R[:, 1] / E1, "-", color=c, label=fr"$\alpha={a:g}$")
        ax[0].plot(R[:, 0], R[:, 4] / E1, "--", color=c, lw=1)
        ax[1].plot(R[:, 0], R[:, 3] / R[:, 0], "-", color=c, label=fr"$M_\parallel/m_\parallel$, $\alpha={a:g}$")
        ax[1].plot(R[:, 0], R[:, 2], ":", color=c, lw=1.2)
    ax[0].plot(W[:, 0], W[:, 1] / w1, "k:", lw=1.2, label=r"weak coupling, $O(\alpha)$")
    ax[0].plot(P[:, 0], P[:, 1] / p1, "k-.", lw=1, label=r"strong coupling, $O(\alpha^2)$")
    ax[0].plot([], [], "-", color="gray", label="anisotropic Feynman trial")
    ax[0].plot([], [], "--", color="gray", lw=1, label=r"$(2E_\perp+E_\parallel)/3$")
    ax[0].set_xscale("log"); ax[0].set_xlabel(r"mass ratio $m_\parallel/m_\perp$")
    ax[0].set_ylabel(r"$E(m_\parallel/m_\perp)\,/\,E(1)$")
    ax[0].set_title("(a) ground-state energy", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel(r"mass ratio $m_\parallel/m_\perp$"); ax[1].set_ylabel("mass enhancement")
    ax[1].set_title(r"(b) $M_\parallel/m_\parallel$ (solid), $M_\perp/m_\perp$ (dotted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "anisotropy.pdf"))
    print("wrote", os.path.join(OUT, "anisotropy.pdf"))


if __name__ == "__main__":
    main()
