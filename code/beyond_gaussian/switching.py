"""Markov-modulated (switching) reversible trial for the Frohlich polaron at finite temperature.

Electron (per Cartesian component, components share the hidden state s):
    r = R + Y1 + Y2,
    R  : Brownian with diffusion D (a bridge on the thermal loop: <dR^2> = D u (1 - u/beta)),
    Yi : Ornstein-Uhlenbeck with fixed zero-point variance sigma_i^2 and rate gamma_i(s) switched by s,
    s  : reversible K-state Markov chain, rates q_ss' = sqrt(pi_s'/pi_s) exp(a_ss'), a symmetric.
Unit short-time diffusion of the electron in every state: D + 2 gamma_1(s) sigma_1^2 + 2 gamma_2(s) sigma_2^2 = 1,
which fixes gamma_2(s).  Given the switching path the electron is Gaussian; averaged over it, it is not.

Because the OU widths do not switch, the generator is block diagonal in the oscillator levels: in the sector with
a quanta in Y1 and b quanta in Y2 (all components) it is A_ab = Q - diag(a gamma_1 + b gamma_2), symmetrisable by
pi^{1/2}, so all its eigenvalues are real and <= 0.  The thermal-loop correlator is then a sum of exponentials with
non-negative weights,
    Phi(k, z) = <e^{ik Delta r_z(z)}> = e^{-k^2 D z(1 - z/beta)/2} sum_l w_l(k) e^{-z E_l},
valid for complex z: real time costs nothing extra (reflection positivity by construction).
K = 1 is a two-mode Gaussian trial (checked against its closed form)."""
import numpy as np
from scipy.special import gammaln, eval_genlaguerre
from scipy.signal import fftconvolve
from scipy.special import erf


def disp2(n, m, eta):
    """|<n|e^{ikx}|m>|^2 for an oscillator with zero-point variance sigma^2, eta = k^2 sigma^2 (array over eta)."""
    lo, hi = min(n, m), max(n, m); d = hi - lo
    eta = np.asarray(eta, float)
    with np.errstate(divide="ignore"):
        lg = -eta + d * np.log(np.maximum(eta, 1e-300)) + gammaln(lo + 1) - gammaln(hi + 1)
    return np.exp(lg) * eval_genlaguerre(lo, d, eta) ** 2


class Switching:
    def __init__(self, D, s1, s2, g1, pi, a, beta, L=10):
        self.D, self.s1, self.s2, self.beta, self.L = D, s1, s2, beta, L
        g1 = np.atleast_1d(np.asarray(g1, float)); K = len(g1); self.K = K
        self.g1 = g1; self.g2 = (1 - D - 2 * g1 * s1 ** 2) / (2 * s2 ** 2)
        if np.any(self.g2 < 1e-6) or np.any(g1 <= 0) or D <= 0:
            raise ValueError("infeasible rates")
        pi = np.asarray(pi, float); pi = pi / pi.sum(); self.pi = pi
        Aq = np.zeros((K, K))
        if K > 1:
            iu = np.triu_indices(K, 1); Aq[iu] = a; Aq = Aq + Aq.T
            S = np.exp(Aq); np.fill_diagonal(S, 0.0)          # symmetric part: q_ss' = sqrt(pi_s'/pi_s) S_ss'
            Qs = S * np.sqrt(np.outer(pi, pi)) / np.outer(pi, pi) * np.sqrt(np.outer(pi, pi))  # = S (symmetrised gen.)
            Qs = S.copy()
            q = np.sqrt(pi[None, :] / pi[:, None]) * S
            np.fill_diagonal(Qs, -q.sum(1))                    # symmetrised generator Pi^1/2 Q Pi^-1/2
        else:
            Qs = np.zeros((1, 1))
        self.Qs = Qs
        # sectors (a, b): eigen-decomposition of the symmetrised A_ab
        self.lam = np.zeros((L + 1, L + 1, K)); self.U = np.zeros((L + 1, L + 1, K, K))
        for i in range(L + 1):
            for j in range(L + 1):
                lam, U = np.linalg.eigh(Qs - np.diag(i * g1 + j * self.g2))
                self.lam[i, j] = lam; self.U[i, j] = U
        g3 = lambda n: (n + 1) * (n + 2) / 2
        self.lnZ_ab = np.log(g3(np.arange(L + 1)))[:, None] + np.log(g3(np.arange(L + 1)))[None, :]
        lm = self.lam.max()
        self.Zn = np.sum(np.exp(self.lnZ_ab[:, :, None] + beta * (self.lam - lm)))
        self.lm = lm
        self._lines = {}

    # ------------------------------------------------------------------ spectral lines of the Y part
    def _W(self, sig, kg):
        """W[a, a', k] = sum_{N=0}^{min} (N+1) |<a-N| e^{ikY_z} |a'-N>|^2 (x, y quanta traced)."""
        L = self.L; eta = (np.asarray(kg) * sig) ** 2
        W = np.zeros((L + 1, L + 1, len(kg)))
        D = np.array([[disp2(n, m, eta) for m in range(L + 1)] for n in range(L + 1)])   # (n, m, k)
        for a in range(L + 1):
            for b in range(L + 1):
                for N in range(min(a, b) + 1):
                    W[a, b] += (N + 1) * D[a - N, b - N]
        return W

    def lines(self, kg):
        """Energies E_l and weights w_l(k) of the Y part: Ypart(k, z) = sum_l w_l(k) e^{-z E_l}."""
        key = (len(kg), float(kg[0]), float(kg[-1]))
        if key in self._lines:
            return self._lines[key]
        L, K, beta = self.L, self.K, self.beta
        W1 = self._W(self.s1, kg); W2 = self._W(self.s2, kg)
        Es, Ws = [], []
        for a in range(L + 1):
            for b in range(L + 1):
                pa = np.exp(beta * (self.lam[a, b] - self.lm)) / self.Zn          # (K,)
                for a2 in range(L + 1):
                    w1 = W1[a, a2]
                    if w1.max() < 1e-14:
                        continue
                    for b2 in range(L + 1):
                        w12 = w1 * W2[b, b2]
                        if w12.max() < 1e-14:
                            continue
                        O = (self.U[a, b].T @ self.U[a2, b2]) ** 2                 # |<i|j'>|^2 (K, K)
                        E = self.lam[a, b][:, None] - self.lam[a2, b2][None, :]   # (K, K)
                        wt = pa[:, None] * O
                        Es.append(E.ravel()); Ws.append(np.outer(wt.ravel(), w12))
        E = np.concatenate(Es); Wt = np.concatenate(Ws)
        # merge identical energies
        key2 = np.round(E, 9); u, inv = np.unique(key2, return_inverse=True)
        Wm = np.zeros((len(u), len(kg))); np.add.at(Wm, inv, Wt)
        keep = Wm.max(1) > 1e-15
        out = (u[keep], Wm[keep]); self._lines[key] = out
        return out

    def phi(self, kg, z):
        """<e^{ik Delta r_z(z)}> for real or complex z (array), k array; returns (nz, nk) and the completeness."""
        z = np.asarray(z); kg = np.asarray(kg, float)
        E, Wl = self.lines(kg)
        Y = np.exp(-np.outer(z, E)) @ Wl
        cm = np.exp(-np.outer(z * (1 - z / self.beta) * self.D, kg ** 2) / 2)
        return cm * Y, Wl.sum(0)

    def W(self, u):
        u = np.atleast_1d(np.asarray(u, float)); k = 1e-3
        P, _ = self.phi(np.array([k]), u)
        return 2 * (1 - P[:, 0].real) / k ** 2

    def W_gauss_K1(self, u):
        """Closed form for K = 1 (test)."""
        b = self.beta; u = np.asarray(u)
        out = self.D * u * (1 - u / b)
        for s, g in ((self.s1, self.g1[0]), (self.s2, self.g2[0])):
            out = out + 2 * s ** 2 * (1 / np.tanh(b * g / 2) - np.cosh(g * (b / 2 - u)) / np.sinh(b * g / 2))
        return out

    # ------------------------------------------------------------------ FHIP response
    def mobility(self, alpha, nq=240, X=None):
        beta = self.beta
        Wh = float(self.W(np.array([beta / 2]))[0])
        X = X or min(600.0, max(60.0, 6 * beta, 30 * np.sqrt(beta * Wh / self.D)))
        x = np.linspace(0, X, int(X * 40)); z = beta / 2 + 1j * x
        qmax = 14 / np.sqrt(Wh); s = np.linspace(0, 1, nq + 1)[1:]; q = qmax * s ** 2; dq = 2 * qmax * s / nq
        E, Wl = self.lines(q)
        Ws = Wl * np.exp(-beta * E / 2)[:, None]                 # e^{-zE} = e^{-beta E/2} e^{-ixE}
        Y = np.exp(-1j * np.outer(x, E)) @ Ws
        Phi = np.exp(-np.outer(z * (1 - z / beta) * self.D, q ** 2) / 2) * Y
        S = (2 * np.cos(x) / np.sinh(beta / 2) * np.sqrt(2) * alpha / (3 * np.pi)) * (Phi * (q ** 2 * dq)[None, :]).sum(1).real
        return 1 / (beta / 2 * (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(S, x))

    def gamma(self, alpha, Om, nq=300, dE=0.01):
        beta = self.beta; Minv = self.D                       # free CM 'mass' 1/D
        nB = 1 / np.expm1(beta)
        qmax = 8 * np.sqrt(2 / Minv * (1 + 2 / beta) + 4 / Minv * float(np.max(Om)))
        q = np.linspace(1e-3, qmax, nq); dqq = q[1] - q[0]
        Emax = float(np.max(Om)) + 30; Eg = np.arange(-Emax, Emax + dE / 2, dE)
        E, Wl = self.lines(q)
        L = np.zeros((len(q), len(Eg)))
        xpos = (E - Eg[0]) / dE; i0 = np.floor(xpos).astype(int); f = xpos - i0
        ok = (i0 >= 0) & (i0 < len(Eg) - 1)
        for i, ff, w in zip(i0[ok], f[ok], Wl[ok]):
            L[:, i] += (1 - ff) * w; L[:, i + 1] += ff * w
        kap = q ** 2 * Minv / (2 * beta); rec = q ** 2 * Minv / 2
        sig = np.sqrt(2 * kap)[:, None]; y = (Eg - 0.5 * (Eg[0] + Eg[-1]))[None, :]
        Kk = np.pi * (erf((y + dE / 2) / (np.sqrt(2) * sig)) - erf((y - dE / 2) / (np.sqrt(2) * sig))) / dE
        Cv = fftconvolve(L * (q ** 2 * dqq)[:, None], Kk, mode="same", axes=1)
        pref = 2 * np.sqrt(2) * alpha / (3 * np.pi)

        def St(Ov):
            out = np.zeros_like(Ov)
            for iq in range(len(q)):
                for amp, eps in ((nB + 1, 1.0), (nB, -1.0)):
                    out += amp * np.interp(Ov - eps - rec[iq], Eg, Cv[iq], left=0.0, right=0.0)
            return pref * out
        return (St(Om) - St(-Om)) / (4 * Om)
