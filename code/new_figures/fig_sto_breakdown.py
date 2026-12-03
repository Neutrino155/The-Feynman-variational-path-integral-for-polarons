"""SrTiO3 at 300 K with three LO branches: Thornber-Feynman friction and energy balance.

Figure: figs/sto_breakdown.pdf  (Sec. 9.3, "Several LO branches")
Data: code/open_problems/part2/sto_300.json, produced by
      cd ../open_problems/part2 && python run_sto.py 300     (uses ebmulti.py)
Rows: [V, F (Thornber-Feynman, T_e = T), T_e (energy balance), F (energy balance)], polaron units
of the top branch (hbar omega_3 = 98.7 meV).
Run from this folder:  python fig_sto_breakdown.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from style_new import apply_style, OUT  # noqa: E402

T = 300.0
beta = 98.7 / (T * 0.0861733)
D = json.load(open(os.path.join(HERE, "..", "open_problems", "part2", "sto_300.json")))
apply_style()
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
for k, c, lab in (("3branch", "C0", "three branches"), ("lumped", "C1", "lumped into top branch"),
                  ("dominant", "C2", "top branch only")):
    R = np.array(D[k]["rows"], float)
    ax[0].plot(R[:, 0], R[:, 1], "--", color=c, lw=1)
    ax[0].plot(R[:, 0], R[:, 3], "-", color=c, label=lab)
    ax[1].semilogy(R[:, 0], R[:, 2] * beta, "-", color=c, label=lab)
ax[0].set_xlabel(r"$V/(r_3\omega_3)$"); ax[0].set_ylabel(r"friction $eE$ ($\hbar\omega_3/r_3$)")
ax[0].legend(frameon=False)
ax[1].set_xlabel(r"$V/(r_3\omega_3)$"); ax[1].set_ylabel(r"$T_e/T$")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "sto_breakdown.pdf"))
print("wrote", os.path.join(OUT, "sto_breakdown.pdf"))
