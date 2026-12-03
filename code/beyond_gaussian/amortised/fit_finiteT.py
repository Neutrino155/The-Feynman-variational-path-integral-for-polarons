"""Finite-temperature correction model: dF(alpha, beta) = F_exact - F_Osaka (Feynman's trial at temperature T),
fitted to the guided-bridge SMC data as dF = -alpha^2 * sum_{i,j} c_ij u^i v^j, u = ln alpha, v = 1/beta
(i <= 2, j <= 2; 9 numbers).  Leave-one-out errors measure the interpolation accuracy.
Writes data/finiteT_model.json."""
import os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "data", "ft_*.json"))]
a = np.array([d["alpha"] for d in R]); b = np.array([d["beta"] for d in R])
dF = np.array([d["F"] - d["F_osaka"] for d in R]); se = np.array([max(d["dF"], 1e-3) for d in R])


def design(a, b):
    u, v = np.log(a), 1 / b
    return np.stack([u ** i * v ** j for i in range(3) for j in range(3)], 1)


def fit(a, b, y, s):
    X = -a[:, None] ** 2 * design(a, b)
    return np.linalg.lstsq(X / s[:, None], y / s, rcond=None)[0]


def predict(c, a, b):
    return -np.asarray(a) ** 2 * (design(np.atleast_1d(a), np.atleast_1d(b)) @ c)


def main():
    c = fit(a, b, dF, se)
    res = dF - predict(c, a, b)
    loo = []
    for i in range(len(a)):
        m = np.arange(len(a)) != i
        ci = fit(a[m], b[m], dF[m], se[m]); loo.append(dF[i] - predict(ci, a[i:i + 1], b[i:i + 1])[0])
    loo = np.array(loo)
    json.dump(dict(c=c.tolist(), form="dF=-a^2 sum c_ij (ln a)^i (1/beta)^j, i,j<=2", n=len(a),
                   rms_resid=float(np.sqrt(np.mean(res ** 2))), rms_loo=float(np.sqrt(np.mean(loo ** 2))),
                   median_rel_loo=float(np.median(np.abs(loo / dF)))), open(os.path.join(HERE, "data", "finiteT_model.json"), "w"), indent=1)
    print("points", len(a), "rms resid", np.sqrt(np.mean(res ** 2)), "rms LOO", np.sqrt(np.mean(loo ** 2)), "median |LOO/dF|", np.median(np.abs(loo / dF)))


if __name__ == "__main__":
    main()
