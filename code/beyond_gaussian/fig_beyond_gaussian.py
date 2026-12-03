"""Figure for Sec. 16: non-Gaussian diffusion trials against Feynman, the optimal Gaussian and DiagMC.
Reads results/final_<alpha>.json (final_eval.py) and the DiagMC table in ../data/reference."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from pvpi import util
plt = util.style(); C = util.C
F = sorted([json.load(open(f)) for f in glob.glob(os.path.join(HERE, "results", "final_*.json"))], key=lambda d: d["alpha"])
dmc = np.loadtxt(os.path.join(util.DATA, "reference", "diagmc_froehlich3d_hahn2018.csv"), delimiter=",", comments="#")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
a = ax[0]
al = np.array([d["alpha"] for d in F]); gain = np.array([d["gain_extrap_sqrt"] for d in F])
err = np.array([abs(d["gain_extrap_sqrt"] - d["gain_extrap_lin"]) for d in F])
EF = np.array([d["feynman"]["E"] for d in F])
og = {3: -0.0033, 5: -0.0086, 7: -0.0121}                         # optimal Gaussian (Table 6.1)
n2 = {3: -0.00247, 5: -0.00722, 7: -0.01114}
a.axhline(0, color="gray", lw=0.8)
a.plot(list(n2), list(n2.values()), "^-", color=C[2], ms=4, label="two fictitious particles")
a.plot(list(og), list(og.values()), "s-", color=C[1], ms=4, label="optimal Gaussian")
a.errorbar(al, gain, err, fmt="o-", color=C[0], ms=4, capsize=2, label="non-Gaussian diffusion")
m = np.isin(dmc[:, 0], al) | (dmc[:, 0] <= max(al))
dE = dmc[m, 1] - np.interp(dmc[m, 0], al, EF) if len(al) > 1 else None
from pvpi import continuum as Cc
EFd = np.array([Cc.solve(np.inf, [(x, 1.0)])[2] for x in dmc[m, 0]])
a.plot(dmc[m, 0], dmc[m, 1] - EFd, "k*", ms=6, label="DiagMC (exact)")
a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$E-E_{\rm Feynman}$ ($\hbar\omega_0$)")
a.set_title("(a) energy below Feynman's bound", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
a = ax[1]
rho = np.linspace(0, 3, 300)
for d, c in zip(F, C):
    p = d["params"]
    if d["kind"] == "rational":
        g = p["kappa"] * rho * (1 + p["a"] * rho ** 2) / (1 + p["b"] * rho ** 2)
    else:
        s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]); cc = np.array(p["c"])
        g = p["kinf"] * rho + (cc[None, :] * rho[:, None] * np.exp(-rho[:, None] ** 2 / (2 * s ** 2))).sum(1)
    kF = d["feynman"]["v"] - d["feynman"]["w"]
    a.plot(rho, g, "-", color=c, label=fr"$\alpha={d['alpha']:g}$")
    a.plot(rho, kF * rho, ":", color=c, lw=1)
a.set_xlabel(r"$\rho=|r-X|$ ($r_0$)"); a.set_ylabel(r"restoring force $g(\rho)$")
a.set_ylim(0, None); a.legend(frameon=False, fontsize=7)
a.set_title("(b) learned force (solid) vs Feynman's spring (dotted)", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(util.FIGS, "beyond_gaussian.pdf"))
for d in F:
    print(d["alpha"], d["kind"], round(d["gain_extrap_sqrt"], 4), round(d["gain_extrap_lin"], 4), round(d["feynman"]["E"] + d["gain_extrap_sqrt"], 4))
