"""Variational mobilities of three materials against temperature, with experimental values.

Figure: figs/materials_mobility.pdf  (Sec. 17.1, "From toy models to materials")

(a) MAPbI3: one effective LO mode (Frost 2017): alpha = 2.39, m_b = 0.104 m_e, f = 2.25 THz.
    Feynman (Osaka) v,w at each T, FHIP DC mobility from the contour formula (Appendix C code).
    Experiment: THz photoconductivity of Milot et al., Adv. Funct. Mater. 25, 6218 (2015),
    Supporting Information Table S1 (effective mobility phi*mu, a lower bound), T >= 140 K
    (tetragonal and cubic phases).
(b) SrTiO3: three LO branches (Devreese, Klimin et al. 2010): hbar omega_j = 21.2, 58.4, 98.7 meV,
    alpha_j = 0.013, 0.414, 1.578; band mass m_b = m_e assumed (alpha_j as given). No experimental
    points are plotted: we did not find tabulated bulk Hall mobilities to quote reliably.
(c) Rubrene: variational lattice (Holstein-Peierls) closure along b, Table 13.2 of the review.
    Experiment at room temperature: Hall mobility ~10 cm^2/Vs (Podzorov et al., PRL 95, 226601
    (2005)); FET mobility up to 20 cm^2/Vs (Podzorov et al., PRL 93, 086602 (2004)).

Run from this folder:  python fig_materials_mobility.py   (a few minutes)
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
hbar, e, me, kB = 1.054571817e-34, 1.602176634e-19, 9.1093837015e-31, 1.380649e-23


sys.path.insert(0, os.path.join(HERE, ".."))
from pvpi import continuum as C   # noqa: E402  (shared Feynman/FHIP library; series mobility)


def solve(b, modes, x0):
    v, w, _ = C.solve(b, modes, x0)
    return v, w


def mobility(v, w, b, modes):
    return C.mobility(v, w, b, modes)


def curve(modes, hw_ref, mb, Ts):
    """mu(T) in cm^2/Vs; hw_ref in J, mb in kg; modes in units of the reference frequency."""
    unit = e / (mb * hw_ref / hbar) * 1e4
    out, x0 = [], (4.0, 3.0)
    for T in Ts:
        b = hw_ref / (kB * T)
        v, w = solve(b, modes, x0); x0 = (v, w)
        out.append(mobility(v, w, b, modes) * unit)
    return np.array(out)


MILOT = np.array([[140, 40], [160, 52], [180, 44], [205, 41], [230, 39], [265, 26], [295, 35],
                  [310, 24], [320, 24], [330, 19], [340, 16], [355, 15], [370, 15]], float)
RUB_T = np.array([100, 150, 200, 250, 300, 350, 400.])
RUB_MU_B = np.array([472, 221, 122, 79, 58, 46, 37.])


def main():
    apply_style()
    cache = os.path.join(HERE, "materials_mobility.json")
    Ts = np.linspace(100, 400, 31)
    if os.path.exists(cache):
        D = json.load(open(cache))
    else:
        hw_mapi = hbar * 2 * np.pi * 2.25e12
        mu_mapi = curve([(2.39, 1.0)], hw_mapi, 0.104 * me, Ts)
        hw = np.array([21.2, 58.4, 98.7]) * 1e-3 * e
        modes = [(a, h / hw[2]) for a, h in zip([0.013, 0.414, 1.578], hw)]
        mu_sto = curve(modes, hw[2], 1.0 * me, Ts)
        D = dict(T=list(Ts), mapi=list(mu_mapi), sto=list(mu_sto))
        json.dump(D, open(cache, "w"), indent=1)
    for k in ("mapi", "sto"):
        print(k, "mu(300 K) =", np.interp(300, D["T"], D[k]))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax[0].plot(D["T"], D["mapi"], "C0-", label="Feynman–FHIP")
    ax[0].plot(MILOT[:, 0], MILOT[:, 1], "ko", ms=3.5, mfc="none", label="THz (Milot 2015)")
    ax[0].set_title(r"(a) MAPbI$_3$", fontsize=9)
    ax[1].plot(D["T"], D["sto"], "C1-", label="Feynman–FHIP,\n3 LO branches")
    ax[1].set_title(r"(b) SrTiO$_3$ ($m_b=m_e$)", fontsize=9)
    ax[2].plot(RUB_T, RUB_MU_B, "C3-o", ms=3, label=r"lattice closure, $\mu_b$")
    ax[2].errorbar([300], [10], fmt="ks", ms=4, label="Hall (2005)")
    ax[2].errorbar([300], [20], fmt="k^", ms=4, mfc="none", label="FET, up to (2004)")
    ax[2].set_title("(c) rubrene (holes)", fontsize=9)
    for a in ax:
        a.set_yscale("log"); a.set_xlabel(r"$T$ (K)"); a.legend(frameon=False, fontsize=6.5)
    ax[0].set_ylabel(r"$\mu$ (cm$^2$/Vs)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "materials_mobility.pdf"))
    print("wrote", os.path.join(OUT, "materials_mobility.pdf"))


if __name__ == "__main__":
    main()
