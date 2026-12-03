"""Finite-temperature training data: exact polaronic free energy F(alpha, beta) by guided-bridge SMC and the
Osaka/Feynman bound.  usage: python ftgrid.py GPU 'alphas' 'betas'  -> amortised/data/ft_<alpha>_<beta>.json"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, jax
from smc_bridge import free_energy
from pvpi import continuum as C
sys.path.insert(0, os.path.join(HERE, "amortised")); from models import DriftModel
for alpha in map(float, sys.argv[2].split(",")):
    for beta in map(float, sys.argv[3].split(",")):
        f = os.path.join(HERE, "amortised", "data", f"ft_{alpha:g}_{beta:g}.json")
        if os.path.exists(f):
            continue
        t0 = time.time()
        v, w, Fv = C.solve(beta, [(alpha, 1.0)])
        s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]) * np.sqrt(3.42 / v)
        mf = os.path.join(HERE, "amortised", "data", "drift_model.json")
        c, wg = DriftModel.load(mf).predict(alpha, v, w) if os.path.exists(mf) else (np.array([v - w, 0, 0, 0, 0, 0.0]), w)
        dt = 0.005 if alpha <= 6 else 0.0025
        nsteps = max(100, int(np.ceil(beta / dt / 25)) * 25)
        Fs, ess = [], []
        for sd in range(3):
            F, e, _ = free_energy(jax.random.PRNGKey(sd), c, s, wg, alpha, beta, N=8192, nsteps=nsteps, R=25)
            Fs.append(F); ess.append(e)
        json.dump(dict(alpha=alpha, beta=beta, F=float(np.mean(Fs)), dF=float(np.std(Fs) / np.sqrt(3)), F_osaka=float(Fv),
                       ESS=float(np.mean(ess)), seconds=time.time() - t0), open(f, "w"))
        print(alpha, beta, np.mean(Fs), Fv, np.mean(ess), time.time() - t0, flush=True)
