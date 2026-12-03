"""Re-run tiers 2-3 from saved exact data (no new sampling): python retier.py results/response_*.json"""
import sys, json, time, os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
sys.argv = [sys.argv[0], ""] + sys.argv[1:]
import response as R
for fn in sys.argv[2:]:
    D = json.load(open(fn)); ex = D["exact"]; a, b = D["alpha"], D["beta"]
    t0 = time.time()
    t2 = R.tier2(a, b, D["tier1"]["sigma"])
    t3 = R.tier3(b, ex["tau"], ex["W"], ex["dW"], t2["sigma"] if t2["converged"] else D["fhip"]["sigma"])
    tau = np.array(ex["tau"]); err = np.maximum(np.array(ex["dW"]), 2e-3 * np.array(ex["W"]))
    for name, d in (("fhip", D["fhip"]), ("tier1", D["tier1"]), ("tier2", t2), ("tier3", t3), ("tier3_fhip_prior", D["tier3_fhip_prior"])):
        Wi = R.W_implied(tau, d["sigma"], b)
        d["W_implied"] = Wi.tolist(); d["W_chi2"] = float(np.sum(((Wi - np.array(ex["W"])) / err) ** 2))
        d["W_maxdev"] = float(np.max(np.abs(Wi / np.array(ex["W"]) - 1)[tau >= 0.1]))      # grid ends at Omega = 40
    t3["prior"] = "tier2" if t2["converged"] else "fhip"
    D["tier2"], D["tier3"] = t2, t3
    json.dump(D, open(fn, "w"))
    print(f"{a:g} {b:g}: FHIP {D['fhip']['mu']:.4g} t1 {D['tier1']['mu']:.4g} t2 {t2['mu']:.4g} conv={t2['converged']} res={t2['residual']:.2g} mix={t2['mix']:.3g} | t3 {t3['mu']:.4g} ({t3['prior']}) / {D['tier3_fhip_prior']['mu']:.4g}  W maxdev fhip {D['fhip']['W_maxdev']:.3f} t1 {D['tier1']['W_maxdev']:.3f} t2 {t2['W_maxdev']:.3f} t3 {t3['W_maxdev']:.3f}  {time.time()-t0:.0f}s", flush=True)
