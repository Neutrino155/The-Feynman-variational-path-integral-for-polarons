"""Tier 1 of the non-Gaussian response: FHIP with an anharmonic two-body trial.

Trial: electron (mass 1) and fictitious particle (mass M) bound by a radial potential V(rho), rho = |r - X|:
    H_t = p^2/2 + P^2/2M + V(rho),   V(rho) = (k/2) rho^2 (1 + a rho^2) / (1 + b rho^2).
a = b gives Feynman's harmonic trial (v^2 = k/mu, w^2 = k/M).  Centre of mass (mass 1+M) is free; the electron is
r = R + c rho with c = M/(1+M).  Relative motion: reduced mass mu = M/(1+M), solved on a radial grid for
l = 0..LMAX.  All trial correlators then have positive spectral representations, so imaginary-time and
real-time (contour) quantities are continuations of the same sums.

Provides
  msd(tau)          imaginary-time MSD per component (to fit the exact W(tau) from the bridge sampler)
  formfactor        orientation-averaged |<n l|e^{ik.rho}|n' l'>|^2 (summed over m')
  mobility / gamma  FHIP memory function on the contour t = x - i beta/2 with the full non-Gaussian
                    density correlator <e^{iq.r(z)} e^{-iq.r(0)}>  (no Gaussian/cumulant approximation)
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn
from sympy.physics.wigner import wigner_3j

LMAX = 6
NSTATE = 6                  # radial states per l
NR = 700


class TwoBody:
    def __init__(self, M, k, a=0.0, b=0.0, beta=np.inf, rmax=None, lmax=LMAX, nstate=NSTATE):
        self.M, self.k, self.a, self.b, self.beta = M, k, a, b, beta
        self.mu = M / (1 + M); self.c = M / (1 + M)
        v = np.sqrt(k / self.mu)
        v_soft = np.sqrt(k * min(1.0, a / b if b > 0 else 1.0) / self.mu)         # softest curvature (large rho)
        self.rmax = rmax or 10 / np.sqrt(self.mu * v_soft)
        self.r = np.linspace(self.rmax / NR, self.rmax, NR); h = self.r[1] - self.r[0]; self.h = h
        V = 0.5 * k * self.r ** 2 * (1 + a * self.r ** 2) / (1 + b * self.r ** 2)
        self.E, self.R, self.L = [], [], []
        for l in range(lmax + 1):
            d = 1 / (self.mu * h * h) + V + l * (l + 1) / (2 * self.mu * self.r ** 2)
            e = -np.ones(NR - 1) / (2 * self.mu * h * h)
            w, U = eigh_tridiagonal(d, e, select="i", select_range=(0, nstate - 1))
            for n in range(nstate):
                u = U[:, n] / np.sqrt(h)                    # u(r) = r R(r), normalised: sum u^2 h = 1
                self.E.append(w[n]); self.R.append(u / self.r); self.L.append(l)
        self.E = np.array(self.E); self.R = np.array(self.R); self.L = np.array(self.L)
        g = (2 * self.L + 1) * np.exp(-(self.E - self.E.min()) * (beta if np.isfinite(beta) else 1e9))
        self.p = g / g.sum()                                # probability of a level (all m)

    # ---------------------------------------------------------------- imaginary-time MSD per component
    def msd(self, tau):
        tau = np.atleast_1d(tau); beta = self.beta
        cm = tau * (1 - tau / beta) / (1 + self.M) if np.isfinite(beta) else tau / (1 + self.M)
        rel = np.zeros_like(tau)
        r3 = self.r ** 3 * self.h
        for i in np.where(self.p > 1e-10)[0]:
            for j in range(len(self.E)):
                dl = self.L[j] - self.L[i]
                if abs(dl) != 1:
                    continue
                ang = (self.L[i] + 1) / (2 * self.L[i] + 1) if dl == 1 else self.L[i] / (2 * self.L[i] + 1)
                d2 = (np.sum(self.R[i] * self.R[j] * r3)) ** 2 * ang / 3          # per component, summed over m'
                dE = self.E[j] - self.E[i]
                if np.isfinite(beta):
                    # <x(tau)x(0)> - <x^2> contribution with thermal occupation of both levels (detailed balance)
                    rel += self.p[i] * d2 * (1 - np.exp(-dE * tau))
                else:
                    rel += self.p[i] * d2 * (1 - np.exp(-dE * tau))
        return cm + 2 * self.c ** 2 * rel * (1.0 if not np.isfinite(beta) else 1.0)

    # ---------------------------------------------------------------- form factors
    def formfactors(self, kgrid, lmaxL=None):
        """A[i, j, ik] = sum_{m'} |<i|e^{i k.rho}|j>|^2 averaged over m of i, for occupied i."""
        occ = np.where(self.p > 1e-8)[0]
        r2h = self.r ** 2 * self.h
        Lm = 2 * int(self.L.max())
        jl = np.array([[spherical_jn(Lq, kk * self.r) for kk in kgrid] for Lq in range(Lm + 1)])   # (L, k, r)
        A = np.zeros((len(occ), len(self.E), len(kgrid)))
        for a_, i in enumerate(occ):
            li = self.L[i]
            for j in range(len(self.E)):
                lj = self.L[j]
                tot = np.zeros(len(kgrid))
                for Lq in range(abs(li - lj), li + lj + 1):
                    if (li + lj + Lq) % 2:
                        continue
                    w3 = float(wigner_3j(li, Lq, lj, 0, 0, 0)) ** 2
                    if w3 == 0:
                        continue
                    I = jl[Lq] @ (self.R[i] * self.R[j] * r2h)
                    tot += (2 * lj + 1) * (2 * Lq + 1) * w3 * I ** 2
                A[a_, j] = tot
        return occ, A

    # ---------------------------------------------------------------- FHIP on the contour
    def contour_S(self, alpha, x, qmax=None, nq=240):
        """S(x - i beta/2) for the Frohlich model (one LO mode, omega_0 = 1) with the non-Gaussian correlator."""
        beta = self.beta
        q = np.linspace(1e-4, qmax or 12 * np.sqrt((1 + self.M) * 2 / beta + 1), nq); dq = q[1] - q[0]
        occ, A = self.formfactors(self.c * q)
        S = np.zeros_like(x, dtype=float)
        z = beta / 2 + 1j * x
        cm = z * (1 - z / beta) / (1 + self.M)                            # complex CM 'MSD' on the contour
        pref = 2 * np.cos(x) / np.sinh(beta / 2) * np.sqrt(2) * alpha / (3 * np.pi)
        # relative part: sum_{i occ, j} p_i A_ij(q) e^{-(E_j - E_i) z}
        for a_, i in enumerate(occ):
            for j in range(len(self.E)):
                ph = np.exp(-(self.E[j] - self.E[i]) * z)                 # (nx,)
                qi = np.sum(q[None, :] ** 2 * A[a_, j][None, :] * np.exp(-q[None, :] ** 2 * cm[:, None] / 2), axis=1) * dq
                S = S + (self.p[i] * ph * qi).real
        return pref * S

    def mobility(self, alpha, X=None, nx=None):
        beta = self.beta
        X = X or max(60.0, 6 * beta); nx = nx or int(X * 40)
        x = np.linspace(0, X, nx)
        S = self.contour_S(alpha, x)
        return 1 / (beta / 2 * (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(S, x)), x, S


def feynman_twobody(v, w, beta):
    """Harmonic two-body trial equivalent to Feynman's (v, w)."""
    M = (v * v - w * w) / (w * w); mu = M / (1 + M)
    return TwoBody(M, mu * v * v, 0.0, 0.0, beta)


def _gamma_spectral(self, alpha, Om, nq=400):
    """Gamma(Omega) = [S~(Omega) - S~(-Omega)] / (4 Omega), with the trial's density correlator in closed form:
    every (level pair, phonon emission/absorption) term is a Gaussian line in frequency, centred at
    +-1 + E_j - E_i + q^2/2(1+M) (recoil of the free centre of mass) with variance 2 q^2/(beta (1+M))."""
    beta, M = self.beta, self.M
    nB = 1 / np.expm1(beta)
    qmax = 8 * np.sqrt(2 * (1 + M) * (1 + 2 / beta) + 4 * (1 + M) * float(np.max(Om)))
    q = np.linspace(1e-3, qmax, nq); dq = q[1] - q[0]
    occ, A = self.formfactors(self.c * q)
    kap = q ** 2 / (2 * beta * (1 + M)); rec = q ** 2 / (2 * (1 + M))
    pref = 2 * np.sqrt(2) * alpha / (3 * np.pi)

    def St(Ov):
        out = np.zeros_like(Ov)
        for a_, i in enumerate(occ):
            for j in range(len(self.E)):
                wq = self.p[i] * A[a_, j] * q ** 2 * dq * np.sqrt(np.pi / kap)          # (nq,)
                if self.p[i] * A[a_, j].max() < 1e-14:
                    continue
                dE = self.E[j] - self.E[i]
                for amp, eps in (((nB + 1), 1.0), (nB, -1.0)):
                    y = Ov[:, None] - eps - dE - rec[None, :]
                    out += amp * np.sum(wq[None, :] * np.exp(-y * y / (4 * kap[None, :])), axis=1)
        return pref * out
    return (St(Om) - St(-Om)) / (4 * Om)


TwoBody.gamma = _gamma_spectral
