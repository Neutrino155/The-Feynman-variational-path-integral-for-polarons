import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax
from scipy.integrate import quad
from smc_bridge import free_energy, Dbeta
from pvpi import continuum as C
s = np.array([0.15, 0.3, 0.6, 1.2, 2.4])
for alpha, beta in [(0.5, 5.0), (3.0, 2.0), (3.0, 5.0)]:
    v, w, Fv = C.solve(beta, [(alpha, 1.0)])
    F1 = -alpha / np.sqrt(np.pi) * quad(lambda u: Dbeta(u, beta) / np.sqrt(u * (1 - u / beta)), 0, beta / 2)[0]
    c = np.array([v - w, 0, 0, 0, 0, 0.0])
    for nsteps in (250, 500, 1000):
        Fs = []
        for seed in range(3):
            t = time.time(); F, ess, _ = free_energy(jax.random.PRNGKey(seed), c, s, w, alpha, beta, N=8192, nsteps=nsteps, R=25); Fs.append(F)
        print(f"alpha={alpha} beta={beta} n={nsteps}: F_smc={np.mean(Fs):.4f}+-{np.std(Fs)/np.sqrt(len(Fs)):.4f} ESS={ess:.3f} | Osaka={Fv:.4f} first-order={F1:.4f} ({time.time()-t:.0f}s/run)", flush=True)
