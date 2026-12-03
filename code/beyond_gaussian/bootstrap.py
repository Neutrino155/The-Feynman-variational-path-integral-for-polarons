"""Bootstrapped importance sampling for the Frohlich polaron ground state:
   guide (diffusion trial) -> SMC on the exact retarded path integral -> regress the drift on the
   resampled paths (forward KL) -> new guide -> ...
Starts from Feynman's trial (a linear force). Each iteration records: the SMC energy (an upper bound in
expectation that becomes exact as N grows), the effective sample size, and the rigorous Jensen bound of
the current guide (sde_bound.py, continuum-corrected estimator).
usage: python bootstrap.py GPU ALPHA [ITER]   -> results/bootstrap_<alpha>.json"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, jax, jax.numpy as jnp
from smc import run, estimates, regression_data, fit_force
import sde_bound
from pvpi import continuum as C

alpha = float(sys.argv[2]); NIT = int(sys.argv[3]) if len(sys.argv) > 3 else 5
v, wF, EF = C.solve(np.inf, [(alpha, 1.0)])
scale = np.sqrt(3.42 / v)                                   # basis widths follow the polaron size
s = np.array([0.15, 0.3, 0.6, 1.2, 2.4]) * scale
c = np.array([v - wF, 0, 0, 0, 0, 0.0])                     # Feynman's linear spring
w = wF
DT = 0.005 if alpha <= 7 else 0.0025
N = 16384; R = int(0.5 / DT); NB = 100; BURN = 25
out = []
for it in range(NIT + 1):
    t0 = time.time()
    lnm, dsum, ess, hr, hX, tt = run(jax.random.PRNGKey(100 + it), jnp.asarray(c, jnp.float32), jnp.asarray(s, jnp.float32),
                                     float(w), alpha, N=N, dt=DT, win=10.0, R=R, nblocks=NB)
    (Es, es), _ = estimates(lnm, dsum, R, DT, BURN, alpha)
    ESS = float(np.mean(np.asarray(ess[BURN:])))
    # rigorous Jensen bound of the current guide (continuum-corrected estimator, same dt)
    sde_bound.S_RBF = jnp.asarray(s)
    p = dict(kinf=jnp.asarray(c[0]), c=jnp.asarray(c[1:]), w=jnp.asarray(w), D=jnp.asarray(0.0))
    Ej, ej, _, _ = sde_bound.energy_jit(p, "rbf", alpha, jax.random.PRNGKey(5), nw=32768, dt=DT, nseg=4)
    rec = dict(iter=it, c=c.tolist(), w=w, E_smc=Es, se_smc=es, ESS=ESS, E_jensen=float(Ej), se_jensen=float(ej),
               seconds=time.time() - t0)
    out.append(rec)
    print(f"alpha={alpha} it={it}: E_smc={Es:.4f}+-{es:.4f}  ESS={ESS:.3f}  E_jensen(dt={DT})={float(Ej):.4f}+-{float(ej):.4f}  {time.time()-t0:.0f}s", flush=True)
    rho, dr = regression_data(hr, hX, tt, DT, 2.0, 9.0, stride=3)
    c = fit_force(rho, dr, s, DT)
os.makedirs("results", exist_ok=True)
json.dump(dict(alpha=alpha, s=s.tolist(), dt=DT, N=N, feynman=dict(v=v, w=wF, E=EF), iters=out),
          open(f"results/bootstrap_{alpha:g}.json", "w"), indent=1)
