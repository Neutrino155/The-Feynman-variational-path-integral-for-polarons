"""Exact imaginary-time density correlator Phi(q, u) = <sin(q|Delta r|)/(q|Delta r|)> of the Frohlich polaron by
guided-bridge SMC (orientation-averaged <e^{iq.Delta r(u)}>), for comparison with trial correlators.
usage: python charfn.py GPU ALPHA BETA -> results/charfn_<alpha>_<beta>.json"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import numpy as np, jax
from smc_bridge import free_energy
from pvpi import continuum as C
QS = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
alpha, beta = float(sys.argv[2]), float(sys.argv[3])
v, w, Fv = C.solve(beta, [(alpha, 1.0)])
s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]) * np.sqrt(3.42 / v)
sys.path.insert(0, os.path.join(HERE, "amortised"))
from models import DriftModel
c, wg = DriftModel.load(os.path.join(HERE, "amortised", "data", "drift_model.json")).predict(alpha, v, w)
dt = 0.005 if alpha <= 6 else 0.0025
nsteps = int(np.ceil(beta / dt / 25)) * 25
t0 = time.time(); Phis = []; Ws = []
for sd in range(4):
    F, e, hist = free_energy(jax.random.PRNGKey(100 + sd), c, s, wg, alpha, beta, N=8192, nsteps=nsteps, R=25)
    h = np.asarray(hist, np.float64)[:, :-1, :]; n = h.shape[1]
    lags = np.unique(np.linspace(1, n // 2, 40).astype(int))
    P = np.zeros((len(lags), len(QS))); W = np.zeros(len(lags))
    for k, L in enumerate(lags):
        d = np.sqrt(np.sum((np.roll(h, -L, axis=1) - h) ** 2, axis=2)).ravel()
        W[k] = np.mean(d * d) / 3
        P[k] = [np.mean(np.sinc(q * d / np.pi)) for q in QS]
    Phis.append(P); Ws.append(W)
Phis = np.array(Phis); Ws = np.array(Ws)
json.dump(dict(alpha=alpha, beta=beta, q=QS.tolist(), tau=(lags * beta / n).tolist(), Phi=Phis.mean(0).tolist(),
               dPhi=(Phis.std(0) / 2).tolist(), W=Ws.mean(0).tolist(), seconds=time.time() - t0),
          open(os.path.join(HERE, "results", f"charfn_{alpha:g}_{beta:g}.json"), "w"))
print("done", alpha, beta, time.time() - t0)
