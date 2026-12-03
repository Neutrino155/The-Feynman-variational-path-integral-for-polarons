"""Timing and cost of the amortised scheme against diagrammatic Monte Carlo.

Training : wall seconds of every SMC data point (one NVIDIA L4 each), finite-T grid, model fits.
Inference: per-call time of the deterministic solves (Feynman / optimal Gaussian / Osaka / FHIP mobility) and
           of the two correction models.
DiagMC   : our minimal implementation (diagmc/diagmc.cpp) on the same node, Xeon Silver 4410Y cores.
Costs are also put on a common footing as time to reach a statistical error of 1e-3 (error ~ cost^-1/2) and as
energy (L4 72 W board power; 4410Y 150 W / 12 cores = 12.5 W per core).
Writes data/cost.json and prints the table."""
import os, sys, json, glob, time, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..")); sys.path.insert(0, os.path.join(HERE, "..", "..", "continuum_and_lattice"))
from models import CorrectionModel
from pvpi import continuum as C
from optg2 import solve_opt
W_GPU, W_CORE = 72.0, 150.0 / 12


def timeit(f, n):
    f(); t = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - t) / n


out = {}
# --------------------------------------------------------------- training (T = 0)
P = sorted([json.load(open(f)) for f in glob.glob(os.path.join(HERE, "data", "point_*.json"))], key=lambda d: d["alpha"])
pts = [dict(alpha=d["alpha"], seconds=d["seconds"], se=d["se_smc"], ESS=d["ESS_last"],
            s_to_1e3=d["seconds"] * (d["se_smc"] / 1e-3) ** 2) for d in P]
out["T0_points"] = pts
out["T0_total_gpu_s"] = float(sum(p["seconds"] for p in pts))
# single-shot SMC with a trained guide at alpha = 5 for several time steps (logs/smc_*.log)
single = []
for f, dt in (("smc_01.log", 0.01), ("smc_005.log", 0.005), ("smc_0025.log", 0.0025)):
    m = re.search(r"learned N=\d+: E_smc=([-\d.]+)\+-([\d.]+).*ESS=([\d.]+)\s+(\d+)s", open(os.path.join(HERE, "..", "logs", f)).read())
    E, se, ess, sec = map(float, m.groups())
    single.append(dict(dt=dt, E=E, se=se, seconds=sec, s_to_1e3=sec * (se / 1e-3) ** 2))
out["smc_alpha5_trained_guide"] = single
FT = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "data", "ft_*.json"))]
out["finiteT_total_gpu_s"] = float(sum(d["seconds"] for d in FT)); out["finiteT_points"] = len(FT)
t = time.perf_counter(); os.system(f"cd {HERE} && python3 -W ignore fit_models.py > /dev/null"); out["fit_T0_s"] = time.perf_counter() - t
t = time.perf_counter(); os.system(f"cd {HERE} && python3 -W ignore fit_finiteT.py > /dev/null"); out["fit_finiteT_s"] = time.perf_counter() - t
# --------------------------------------------------------------- inference
M = CorrectionModel(json.load(open(os.path.join(HERE, "data", "correction_model.json")))["p"])
cT = np.array(json.load(open(os.path.join(HERE, "data", "finiteT_model.json")))["c"])
from fit_finiteT import predict as ft_predict
inf = {}
inf["correction_T0_us"] = 1e6 * timeit(lambda: M(7.0), 20000)
inf["correction_finiteT_us"] = 1e6 * timeit(lambda: ft_predict(cT, 7.0, 3.0), 20000)
inf["feynman_T0_ms"] = 1e3 * timeit(lambda: C.solve(np.inf, [(7.0, 1.0)]), 20)
inf["osaka_beta3_ms"] = 1e3 * timeit(lambda: C.solve(3.0, [(7.0, 1.0)]), 20)
v, w, _ = C.solve(3.0, [(7.0, 1.0)])
inf["fhip_mobility_ms"] = 1e3 * timeit(lambda: C.mobility(v, w, 3.0, [(7.0, 1.0)]), 20)
inf["optimal_gaussian_T0_s"] = timeit(lambda: solve_opt(7.0, verbose=False), 2)
out["inference"] = inf
# --------------------------------------------------------------- DiagMC (minimal implementation)
dmc = []
for f in sorted(glob.glob(os.path.join(HERE, "..", "diagmc", "run_a*.txt"))):
    m = re.search(r"alpha=([\d.]+) E=([-\d.]+) \+- ([\d.]+).*core-seconds=(\d+)", open(f).read().strip().splitlines()[-1])
    a, E, se, cs = map(float, m.groups())
    dmc.append(dict(alpha=a, E=E, se=se, core_s=cs, core_s_to_1e3=cs * (se / 1e-3) ** 2))
out["diagmc_minimal"] = dmc
json.dump(out, open(os.path.join(HERE, "data", "cost.json"), "w"), indent=1)

print("TRAINING (T=0): alpha  GPU-s  se  ESS  GPU-s to 1e-3")
for p in pts:
    print(f"  {p['alpha']:5.1f} {p['seconds']:7.0f} {p['se']:.4f} {p['ESS']:.3f} {p['s_to_1e3']:8.1f}")
print(f"  total {out['T0_total_gpu_s']/3600:.2f} GPU-h; finite-T grid {out['finiteT_points']} points {out['finiteT_total_gpu_s']/3600:.2f} GPU-h; fits {out['fit_T0_s']:.1f}+{out['fit_finiteT_s']:.1f} s")
print("single SMC, trained guide, alpha=5:", [(s["dt"], round(s["seconds"]), s["se"], round(s["s_to_1e3"], 1)) for s in single])
print("INFERENCE:", {k: round(v, 3) for k, v in inf.items()})
print("DiagMC minimal:", [(d["alpha"], d["E"], d["se"], d["core_s"], round(d["core_s_to_1e3"])) for d in dmc])
