import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1] if len(sys.argv) > 1 else "0"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax, jax.numpy as jnp
from sde_bound import energy_jit, feynman_linear_params
# Feynman optimum at alpha = 3: v = 3.42128, w = 2.56029, E = -3.13333
p = {k: jnp.asarray(v) for k, v in feynman_linear_params(3.42128, 2.56029).items()}
for dt in (0.02, 0.01, 0.005, 0.0025):
    t = time.time()
    E, se, c, a = energy_jit(p, "linear", 3.0, jax.random.PRNGKey(0), nw=65536, dt=dt, nseg=8)
    print(f"dt={dt}: E={float(E):.5f} +- {float(se):.5f}  cost={float(c):.5f} (exact {3*(3.42128-2.56029)**2/(4*3.42128):.5f})  attr={float(a):.5f}  {time.time()-t:.1f}s", flush=True)
