"""Figures for the amortised non-Gaussian scheme (Sec. 16.6):
  figs/nongauss_amortised.pdf : (a) T = 0 correction, SMC training data, 4-number model and DiagMC;
                                (b) residuals against DiagMC; (c) finite-T correction dF(alpha, beta) and model;
                                (d) cost: SMC (GPU-s) and minimal DiagMC (core-s) to an error of 1e-3, and inference
  figs/nongauss_response.pdf  : (a) DC mobility of the three response tiers relative to FHIP;
                                (b, c) T ~ 0 optical conductivity at alpha = 5.25, 6.5 against DiagMC
Reads amortised/data/*.json and results/response_*.json."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AM = os.path.join(HERE, "amortised")
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, AM); sys.path.insert(0, os.path.join(HERE, "..", "continuum_and_lattice"))
from pvpi import util
from models import CorrectionModel, PEKAR_GAP
from fit_finiteT import predict as ft_predict
plt = util.style(); C = util.C
dmc = np.loadtxt(os.path.join(util.DATA, "reference", "diagmc_froehlich3d_hahn2018.csv"), delimiter=",", comments="#")
P = sorted([json.load(open(f)) for f in glob.glob(os.path.join(AM, "data", "point_*.json"))], key=lambda d: d["alpha"])
M = CorrectionModel(json.load(open(os.path.join(AM, "data", "correction_model.json")))["p"])
cache = os.path.join(AM, "data", "optgauss.json")
OG = json.load(open(cache)) if os.path.exists(cache) else {}
if any(str(float(x)) not in OG for x in dmc[:, 0]):
    from optg2 import solve_opt
    for x in dmc[:, 0]:
        if str(float(x)) not in OG:
            OG[str(float(x))] = float(solve_opt(float(x), verbose=False)[1])
    json.dump(OG, open(cache, "w"), indent=1)
EGd = np.array([OG[str(float(x))] for x in dmc[:, 0]])

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
# ---------------------------------------------------------------- (a) correction / alpha^2
a = ax[0, 0]
al = np.array([d["alpha"] for d in P]); train = np.array([max(d["ESS_first"], d["ESS_last"]) >= 0.05 for d in P]); dE = np.array([d["E_smc"] - d["E_optgauss"] for d in P]); se = np.array([d["se_smc"] for d in P])
x = np.linspace(0.3, 16, 300)
a.plot(x, -M(x) / x ** 2 * 1e3, "-", color=C[0], label="4-number model")
a.errorbar(al[train], -dE[train] / al[train] ** 2 * 1e3, se[train] / al[train] ** 2 * 1e3, fmt="o", color=C[0], ms=4, mfc="white", capsize=2, label="bootstrapped SMC (training)")
if (~train).any():
    a.errorbar(al[~train], -dE[~train] / al[~train] ** 2 * 1e3, se[~train] / al[~train] ** 2 * 1e3, fmt="x", color=C[0], ms=4, capsize=2, label="SMC, ESS $<5\%$ (not used)")
a.errorbar(dmc[:, 0], -(dmc[:, 1] - EGd) / dmc[:, 0] ** 2 * 1e3, dmc[:, 2] / dmc[:, 0] ** 2 * 1e3, fmt="*", color="k", ms=5, capsize=1.5, label="DiagMC (Hahn et al.)")
a.axhline(PEKAR_GAP * 1e3, color="gray", ls=":", lw=1)
a.text(15.8, PEKAR_GAP * 1e3 - 0.15, "strong-coupling gap", fontsize=7, ha="right", va="top", color="gray")
a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$-(E-E_{\rm G})/\alpha^2$ ($10^{-3}\hbar\omega_0$)")
a.set_xlim(0, 16); a.set_ylim(1.5, 5.5)
a.legend(frameon=False, fontsize=7, loc="upper right")
a.set_title("(a) non-Gaussian correction at $T=0$", fontsize=9, loc="left")
# ---------------------------------------------------------------- (b) residuals vs DiagMC
a = ax[0, 1]
a.axhline(0, color="gray", lw=0.8)
a.fill_between(dmc[:, 0], -dmc[:, 2], dmc[:, 2], color="gray", alpha=0.25, lw=0, label="DiagMC error bar")
Ed = dict(zip(dmc[:, 0], dmc[:, 1]))
res = np.array([d["E_smc"] - Ed[d["alpha"]] for d in P])
a.errorbar(al[train], res[train], se[train], fmt="o", color=C[0], ms=4, mfc="white", capsize=2, label="SMC $-$ DiagMC")
if (~train).any():
    a.errorbar(al[~train], res[~train], se[~train], fmt="x", color=C[0], ms=4, capsize=2, label="SMC, ESS $<5\%$")
a.plot(dmc[:, 0], EGd + M(dmc[:, 0]) - dmc[:, 1], "s", color=C[1], ms=4, label=r"$E_{\rm G}+\Delta E_{\rm model}$ $-$ DiagMC")
a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"$E-E_{\rm DiagMC}$ ($\hbar\omega_0$)"); a.set_ylim(-0.06, 0.1)
a.axvspan(max(al[train]) + 0.5, 16, color=C[4], alpha=0.08, lw=0)
a.text(max(al[train]) + 0.7, 0.093, "extrapolation", fontsize=7, color=C[4], va="top")
a.legend(frameon=False, fontsize=7, loc="lower left", ncol=2)
a.set_title("(b) accuracy against DiagMC", fontsize=9, loc="left")
# ---------------------------------------------------------------- (c) finite temperature
a = ax[1, 0]
FT = [json.load(open(f)) for f in glob.glob(os.path.join(AM, "data", "ft_*.json"))]
cT = np.array(json.load(open(os.path.join(AM, "data", "finiteT_model.json")))["c"])
ib = np.linspace(0, 2.05, 100)
for k, alp in enumerate((1, 3, 5, 7)):
    pts = sorted([d for d in FT if d["alpha"] == alp], key=lambda d: d["beta"])
    a.errorbar([1 / d["beta"] for d in pts], [-(d["F"] - d["F_osaka"]) / alp ** 2 * 1e3 for d in pts], [d["dF"] / alp ** 2 * 1e3 for d in pts],
               fmt="o", color=C[k], ms=4, mfc="white", capsize=2)
    a.plot(ib, -ft_predict(cT, alp * np.ones_like(ib), 1 / np.maximum(ib, 1e-6)) / alp ** 2 * 1e3, "-", color=C[k], label=fr"$\alpha={alp}$")
a.set_xlabel(r"$k_BT/\hbar\omega_0=1/\beta$"); a.set_ylabel(r"$-(F-F_{\rm Osaka})/\alpha^2$ ($10^{-3}\hbar\omega_0$)")
a.legend(frameon=False, fontsize=7, ncol=2); a.set_ylim(0, None)
a.set_title("(c) correction at finite temperature", fontsize=9, loc="left")
# ---------------------------------------------------------------- (d) cost
a = ax[1, 1]
cost = json.load(open(os.path.join(AM, "data", "cost.json")))
tp = cost["T0_points"]
a.semilogy([p["alpha"] for p in tp], [p["s_to_1e3"] for p in tp], "o-", color=C[0], ms=4, mfc="white", label="bootstrapped SMC, per point (GPU-s)")
s1 = [s for s in cost["smc_alpha5_trained_guide"] if s["dt"] == 0.01][0]
a.semilogy([5], [s1["s_to_1e3"]], "D", color=C[2], ms=5, label=r"one SMC run, trained guide (GPU-s)")
dd = cost["diagmc_minimal"]
a.semilogy([d["alpha"] for d in dd], [d["core_s_to_1e3"] for d in dd], "*", color="k", ms=7, label="minimal DiagMC (core-s)")
inf = cost["inference"]
for y, lab, c in ((inf["correction_T0_us"] * 1e-6, r"model correction (%.0f $\mu$s)" % inf["correction_T0_us"], C[1]),
                  (inf["feynman_T0_ms"] * 1e-3, r"Feynman solve (%.1f s)" % (inf["feynman_T0_ms"] * 1e-3), C[5]),
                  (inf["optimal_gaussian_T0_s"], r"optimal Gaussian solve (%.0f s)" % inf["optimal_gaussian_T0_s"], C[3])):
    a.axhline(y, color=c, ls="--", lw=1); a.text(max(p["alpha"] for p in tp) + 0.4, y * 1.5, lab, fontsize=7, color=c, ha="right", va="bottom") if y < 1e-3 else a.text(max(p["alpha"] for p in tp) + 0.4, y * 0.45, lab, fontsize=7, color=c, ha="right", va="top")
a.set_xlabel(r"$\alpha$"); a.set_ylabel(r"seconds for $\sigma_E=10^{-3}\hbar\omega_0$")
a.set_xlim(0.4, max(p["alpha"] for p in tp) + 0.6); a.set_ylim(1e-6, 1e9)
a.legend(frameon=False, fontsize=7, loc="upper left")
a.set_title("(d) cost: training and inference", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(util.FIGS, "nongauss_amortised.pdf"))

# ================================================================ response figure
R = {(d["alpha"], d["beta"]): d for d in (json.load(open(f)) for f in glob.glob(os.path.join(HERE, "results", "response_*.json")))}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
a = ax[0]
keys = sorted([k for k in R if k[1] <= 5])
xs = np.arange(len(keys))
for j, (name, lab, mk, c) in enumerate((("tier1", "tier 1: anharmonic trial", "o", C[0]), ("tier2", "tier 2: Thornber closure", "s", C[1]),
                                         ("tier3", "tier 3: max-ent, tier-2 prior", "^", C[2]), ("tier3_fhip_prior", "tier 3: max-ent, FHIP prior", "v", C[3]))):
    y = np.array([R[k][name]["mu"] / R[k]["fhip"]["mu"] for k in keys])
    ok = np.array([R[k][name].get("converged", True) for k in keys])
    a.plot(xs[ok] + 0.1 * (j - 1.5), y[ok], mk, color=c, ms=4, label=lab)
    if (~ok).any():
        a.plot(xs[~ok] + 0.1 * (j - 1.5), np.ones((~ok).sum()) * 0.55, "x", color=c, ms=5)
a.axhline(1, color="gray", lw=0.8)
a.set_xticks(xs); a.set_xticklabels([f"{k[0]:g},{k[1]:g}" for k in keys], fontsize=7)
a.set_xlabel(r"$\alpha,\ \beta\hbar\omega_0$"); a.set_ylabel(r"$\mu/\mu_{\rm FHIP}$"); a.set_ylim(0.5, 3)
a.text(xs[-1], 0.6, "x: not converged", fontsize=6.5, ha="right", color=C[1])
a.legend(frameon=False, fontsize=6.5, loc="upper left")
a.set_title("(a) DC mobility", fontsize=9, loc="left")
D = np.load(os.path.join(HERE, "..", "open_problems", "part2", "dmc_defilippis2006.npz"))
for a, alp in zip(ax[1:], (5.25, 6.5)):
    d = D[str(alp)]; m = d[:, 0] > 0.5
    a.plot(d[m, 0], d[m, 1], "o", mfc="none", color="k", ms=3, label="DiagMC")
    if (alp, 20.0) in R:
        r = R[(alp, 20.0)]; Om = np.array(r["Om"])
        for name, lab, c, ls in (("fhip", "FHIP", C[5], "-"), ("tier1", "tier 1", C[0], "-"), ("tier3_fhip_prior", "tier 3", C[3], "--")):
            a.plot(Om, r[name]["sigma"], ls, color=c, lw=1.2, label=lab)
    a.set_xlim(0, d[m, 0].max()); a.set_ylim(0, 1.3 * d[m, 1].max())
    a.set_xlabel(r"$\Omega/\omega_0$")
    a.set_title(fr"({'bc'[int(alp > 6)]}) Re$\,\sigma(\Omega)$, $\alpha={alp:g}$, $\beta=20$", fontsize=9, loc="left")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(util.FIGS, "nongauss_response.pdf"))
print("wrote nongauss_amortised.pdf, nongauss_response.pdf")
