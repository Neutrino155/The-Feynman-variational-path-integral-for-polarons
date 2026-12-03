"""The two small models of the amortised scheme.

DriftModel: (alpha) -> guide drift coefficients, by monotone-safe cubic interpolation in log alpha of the
  coefficients relative to Feynman's spring (v - w).  Used only to start SMC with a good guide.
CorrectionModel: the non-Gaussian correction dE(alpha) = E_exact - E_optimal_Gaussian, in the constrained
  form  dE = -alpha^2 [G + (p0 + p1 alpha)/(1 + p2 alpha + p3^2 alpha^3)],  G = 0.108513 - 1/(3 pi),
  so the exact strong-coupling gap to the Gaussian is built in.  Four free numbers; inference is a
  closed-form evaluation.
"""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

PEKAR_GAP = 0.108513 - 1 / (3 * np.pi)          # exact minus Gaussian strong-coupling alpha^2 coefficient


class DriftModel:
    def __init__(self, alphas, rel_c, w_ratio):
        self.alphas = np.asarray(alphas); self.rel_c = np.asarray(rel_c); self.w_ratio = np.asarray(w_ratio)

    def predict(self, alpha, v, wF):
        la = np.log(np.clip(alpha, self.alphas.min(), self.alphas.max()))
        rc = np.array([PchipInterpolator(np.log(self.alphas), self.rel_c[:, k])(la) for k in range(self.rel_c.shape[1])])
        wr = PchipInterpolator(np.log(self.alphas), self.w_ratio)(la)
        return rc * (v - wF), float(wr * wF)

    def save(self, f):
        json.dump(dict(alphas=self.alphas.tolist(), rel_c=self.rel_c.tolist(), w_ratio=self.w_ratio.tolist()), open(f, "w"))

    @classmethod
    def load(cls, f):
        d = json.load(open(f)); return cls(d["alphas"], d["rel_c"], d["w_ratio"])


class CorrectionModel:
    """dE(alpha) = -alpha^2 [PEKAR_GAP + (p0 + p1 alpha) / (1 + p2 alpha + p3^2 alpha^3)]: four numbers.
    Small alpha: dE ~ -(PEKAR_GAP + p0) alpha^2 (the O(alpha^2) gap of the Gaussian trial);
    large alpha: -PEKAR_GAP alpha^2 + const, the exact strong-coupling gap to the Gaussian."""
    def __init__(self, p=None):
        self.p = p

    @staticmethod
    def f(p, a):
        return -a ** 2 * (PEKAR_GAP + (p[0] + p[1] * a) / (1 + p[2] * a + p[3] ** 2 * a ** 3))

    def fit(self, a, dE, se):
        r = least_squares(lambda p: (self.f(p, a) - dE) / se, x0=[0.001, 0.0, 0.1, 0.1], max_nfev=20000)
        self.p = r.x; self.chi2 = float(np.sum(r.fun ** 2)); self.dof = len(a) - len(r.x)
        return self

    def __call__(self, a):
        return self.f(self.p, np.asarray(a, float))

    def save(self, f):
        json.dump(dict(p=list(self.p), form="dE=-a^2[PEKAR_GAP+(p0+p1 a)/(1+p2 a+p3^2 a^3)]"), open(f, "w"))
