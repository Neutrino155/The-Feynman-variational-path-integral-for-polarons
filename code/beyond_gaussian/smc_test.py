import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, jax, jax.numpy as jnp
from smc import run, estimates
alpha = 5.0
DT = float(sys.argv[2])
d = json.load(open("results/final_5.json"))      # rbf best at alpha=5
p = d["params"]
s = jnp.array([0.15, 0.3, 0.6, 1.2, 2.4], jnp.float32)
c = jnp.array([p["kinf"]] + list(p["c"]), jnp.float32)
w = float(p["w"])
# Feynman linear guide for comparison
F = d["feynman"]; cF = jnp.array([F["v"] - F["w"], 0, 0, 0, 0, 0], jnp.float32)
for name, cc, ww in (("feynman", cF, float(F["w"])), ("learned", c, w)):
    for N in (16384,):
        t0 = time.time()
        lnm, dsum, ess, *_ = run(jax.random.PRNGKey(7), cc, s, ww, alpha, N=N, dt=DT, win=10.0, R=int(0.5/DT), nblocks=120)
        (Es, es), (Ej, ej) = estimates(lnm, dsum, int(0.5/DT), DT, 30, alpha)
        print(f"{name} N={N}: E_smc={Es:.4f}+-{es:.4f}  E_jensen={Ej:.4f}+-{ej:.4f}  ESS={float(np.mean(ess[30:])):.3f}  {time.time()-t0:.0f}s", flush=True)
