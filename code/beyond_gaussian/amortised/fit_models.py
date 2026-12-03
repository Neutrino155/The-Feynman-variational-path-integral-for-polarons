"""Refit the amortised drift model and the correction model from all data points; report held-out DiagMC errors."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from models import DriftModel, CorrectionModel
P = sorted([json.load(open(f)) for f in glob.glob(os.path.join(HERE, "data", "point_*.json"))], key=lambda d: d["alpha"])
if not P:
    sys.exit()
a = np.array([d["alpha"] for d in P])
relc = np.array([np.array(d["c_final"]) / (d["v"] - d["w"]) for d in P]); wr = np.array([d["w_final"] / d["w"] for d in P])
if len(P) >= 2:
    DriftModel(a, relc, wr).save(os.path.join(HERE, "data", "drift_model.json.tmp"))
    os.replace(os.path.join(HERE, "data", "drift_model.json.tmp"), os.path.join(HERE, "data", "drift_model.json"))
P_all = P
P = [d for d in P if max(d["ESS_first"], d["ESS_last"]) >= 0.05]        # quality gate: weight degeneracy biases ln Z
a = np.array([d["alpha"] for d in P])
if len(P) >= 5:
    dE = np.array([d["E_smc"] - d["E_optgauss"] for d in P]); se = np.array([max(d["se_smc"], 1e-3) for d in P])
    M = CorrectionModel().fit(a, dE, se); M.save(os.path.join(HERE, "data", "correction_model.json"))
    dmc = np.loadtxt(os.path.join(HERE, "..", "..", "data", "reference", "diagmc_froehlich3d_hahn2018.csv"), delimiter=",", comments="#")
    loo = np.array([CorrectionModel().fit(a[np.arange(len(a)) != i], dE[np.arange(len(a)) != i], se[np.arange(len(a)) != i])(a[i]) - dE[i]
                    for i in range(len(a))])
    print("correction params", np.round(M.p, 6), "chi2/dof", round(M.chi2 / max(M.dof, 1), 2), "LOO rms", round(float(np.sqrt(np.mean(loo ** 2))), 4))
    ref = {r[0]: (r[1], r[2]) for r in dmc}
    for d in P_all:
        print(f"alpha={d['alpha']:5.2f} E_G={d['E_optgauss']:.4f} E_smc={d['E_smc']:.4f}+-{d['se_smc']:.4f} model={d['E_optgauss'] + M(d['alpha']):.4f} DiagMC={ref.get(d['alpha'], (np.nan,))[0]:.4f} ESS {d['ESS_first']:.3f}->{d['ESS_last']:.3f} ({d['guide']})")
