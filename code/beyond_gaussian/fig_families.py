"""figs/nongauss_families.pdf: richer reversible trials (Jacobi chains, jchain.py) optimised by the free energy.
N1: one anharmonic mode; A: two anharmonic modes; B: one anharmonic mode + three harmonic cloud modes.
(a) fraction of the exact gap F_Osaka - F closed; (b) mu / mu_FHIP (beta <= 5); (c) W_trial / W_exact - 1 at tau = beta/2."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from pvpi import util
plt = util.style(); C = util.C


def ld(n):
    f = os.path.join(HERE, "results", n + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


tags = ["1_1", "1_2", "1_5", "3_1", "3_2", "3_5", "5_1", "5_2", "5_5", "5.25_20", "6.5_20"]
fams = (("N1", "one anharmonic mode", "o", C[0]), ("A", "two anharmonic modes", "s", C[1]), ("B", "anharmonic + harmonic cloud", "D", C[2]))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
x = np.arange(len(tags))
for j, (f, lab, mk, c) in enumerate(fams):
    R = [ld(f"chainresp_{f}_{t}") for t in tags]
    fr = [(r["F_osaka"] - r["F"]) / (r["F_osaka"] - r["F_exact"]) if r else np.nan for r in R]
    ax[0].plot(x + 0.15 * (j - 1), np.array(fr) * 100, mk, color=c, ms=4, label=lab)
    T = [i for i, t in enumerate(tags) if not t.endswith("_20")]
    capped = lambda i: max(m[0] for m in ld(f"chain_{f}_{tags[i]}")["modes"]) > 150     # optimum on the mass cap
    mu = [R[i]["mu"] / R[i]["mu_fhip"] if R[i] and not capped(i) else np.nan for i in T]
    ax[1].plot(np.arange(len(T)) + 0.15 * (j - 1), mu, mk, color=c, ms=4)
    we = [R[i]["W_trial_end"] * 100 if R[i] else np.nan for i in range(len(tags))]
    ax[2].plot(x + 0.15 * (j - 1), we, mk, color=c, ms=4)
T = [t for t in tags if not t.endswith("_20")]
y2 = []
for t in T:
    d = ld(f"response_{t}")
    y2.append(d["tier2"]["mu"] / d["fhip"]["mu"] if d["tier2"].get("converged", True) else np.nan)
ax[1].plot(np.arange(len(T)) + 0.35, y2, "_", color=C[3], ms=7, mew=1.5, label="Gaussian Thornber (tier 2)")
ax[1].axhline(1, color="gray", lw=0.8); ax[1].set_ylim(0.85, 1.6)
for a, tt in ((ax[0], tags), (ax[2], tags), (ax[1], T)):
    a.set_xticks(np.arange(len(tt))); a.set_xticklabels([t.replace("_", ",") for t in tt], rotation=90, fontsize=6.5)
    a.set_xlabel(r"$\alpha,\beta$")
ax[0].set_ylabel(r"gap closed (%)"); ax[0].set_ylim(0, 15); ax[0].legend(frameon=False, fontsize=6.5, loc="upper left")
ax[0].set_title("(a) free energy", fontsize=9, loc="left")
ax[1].set_ylabel(r"$\mu/\mu_{\rm FHIP}$"); ax[1].legend(frameon=False, fontsize=6, loc="upper left")
ax[1].set_title("(b) DC mobility", fontsize=9, loc="left")
ax[2].axhline(0, color="k", lw=0.8); ax[2].set_ylabel(r"$W_{\rm trial}/W_{\rm exact}-1$ at $\tau=\beta/2$ (%)")
ax[2].set_title("(c) path spread", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(os.path.join(util.FIGS, "nongauss_families.pdf"))
print("wrote nongauss_families.pdf")
