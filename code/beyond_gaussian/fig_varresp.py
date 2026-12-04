"""figs/nongauss_varresp.pdf: the reversible two-body trial as a KL projection (Sec. 16.6).
(a) free-energy gain over Osaka against the exact gap; (b) mu / mu_FHIP for the variational (reverse-KL) trial, the
projected-Thornber solution and the forward-KL fit, with the earlier tiers for reference; (c) W(tau)/W_exact - 1 at
alpha = beta = 5 for the trial paths and for the conductivities they imply."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from pvpi import util
plt = util.style(); C = util.C
ld = lambda n, t: json.load(open(os.path.join(HERE, "results", f"{n}_{t}.json"))) if os.path.exists(os.path.join(HERE, "results", f"{n}_{t}.json")) else None
tags = ["1_1", "1_2", "1_5", "3_1", "3_2", "3_5", "5_1", "5_2", "5_5", "5.25_20", "6.5_20"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1.3, 1]))
x = np.arange(len(tags)); lab = [t.replace("_", ",") for t in tags]
a = ax[0]
gap = [ld("varresp", t)["F_osaka"] - ld("varresp", t)["F_exact"] for t in tags]
gain = [ld("varresp", t)["F_osaka"] - ld("varresp", t)["F_var"] for t in tags]
a.bar(x, gap, color=C[5], alpha=0.35, label=r"exact gap $F_{\rm Osaka}-F$")
a.bar(x, gain, color=C[0], label="two-body trial gain")
a.set_xticks(x); a.set_xticklabels(lab, rotation=90, fontsize=6.5); a.set_xlabel(r"$\alpha,\beta$")
a.set_ylabel(r"$\hbar\omega_0$"); a.legend(frameon=False, fontsize=6.5, loc="upper left")
a.set_title("(a) free energy", fontsize=9, loc="left")
a = ax[1]
T = [t for t in tags if not t.endswith("_20")]; xx = np.arange(len(T))
ser = [("varresp", "mu", "o", C[0], "reverse KL (min $F$)"), ("selfcons", "mu_sc", "s", C[2], "projected Thornber"),
       ("fwdfit", "mu", "D", C[1], "forward KL (fit to paths)")]
for j, (n, key, mk, c, l) in enumerate(ser):
    y = [ld(n, t)[key] / ld("response", t)["fhip"]["mu"] if ld(n, t) else np.nan for t in T]
    a.plot(xx + 0.12 * (j - 1), y, mk, color=c, ms=4, label=l)
y2 = [ld("response", t)["tier2"]["mu"] / ld("response", t)["fhip"]["mu"] if ld("response", t)["tier2"].get("converged", True) else np.nan for t in T]
y3 = [ld("response", t)["tier3_fhip_prior"]["mu"] / ld("response", t)["fhip"]["mu"] for t in T]
a.plot(xx + 0.3, y2, "_", color=C[3], ms=7, mew=1.5, label="Thornber, Gaussian (tier 2)")
a.plot(xx + 0.3, y3, "x", color=C[4], ms=4, label="max-ent (tier 3)")
a.axhline(1, color="gray", lw=0.8); a.set_ylim(0.6, 2.4)
a.set_xticks(xx); a.set_xticklabels([t.replace("_", ",") for t in T], rotation=90, fontsize=6.5); a.set_xlabel(r"$\alpha,\beta$")
a.set_ylabel(r"$\mu/\mu_{\rm FHIP}$"); a.legend(frameon=False, fontsize=6, loc="upper left")
a.set_title("(b) DC mobility", fontsize=9, loc="left")
a = ax[2]
R = ld("varresp", "5_5"); D = ld("response", "5_5"); tau = np.array(R["tau"]); We = np.array(R["W_exact"]); m = tau >= 0.1
import twobody as TB
from response import W_implied, W_GRID, sigma_from_gamma
fb = TB.feynman_twobody(D["exact"]["v"], D["exact"]["w"], 5.0)
Fw = ld("fwdfit", "5_5"); Sc = ld("selfcons", "5_5")
tbf = TB.TwoBody(*[Fw["params"][k] for k in "Mkab"], 5.0, lmax=8, nstate=10)
for y, c, ls, l in ((fb.msd(tau), C[5], "-", "Feynman trial"), (np.array(R["W_trial"]), C[0], "-", "reverse-KL trial"),
                    (tbf.msd(tau), C[1], "-", "forward-KL trial"),
                    (np.array(R["W_implied"]), C[0], "--", r"from $\sigma$ of reverse-KL"),
                    (W_implied(tau, Fw["sigma"], 5.0), C[1], "--", r"from $\sigma$ of forward-KL"),
                    (W_implied(tau, Sc["sigma"], 5.0), C[2], "--", r"from $\sigma$, projected Thornber")):
    a.plot(tau[m] / 5, (y / We - 1)[m] * 100, ls, color=c, lw=1.2, label=l)
a.axhline(0, color="k", lw=0.8)
a.set_xlabel(r"$\tau/\beta$"); a.set_ylabel(r"$W/W_{\rm exact}-1$ (%)")
a.set_ylim(-26, 3); a.legend(frameon=False, fontsize=6, loc="lower left", ncol=1); a.set_title(r"(c) $W(\tau)$, $\alpha=\beta=5$", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(util.FIGS, "nongauss_varresp.pdf"))
print("wrote nongauss_varresp.pdf")
