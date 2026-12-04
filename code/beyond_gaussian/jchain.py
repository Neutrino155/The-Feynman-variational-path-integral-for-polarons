"""Reversible multi-mode trials: a Jacobi chain of fictitious particles, each relative coordinate in its own
(an)harmonic radial potential.

Coordinates: rho_1 = r - X_1, rho_{i+1} = R_{1..i} - X_{i+1} (R_{1..i} the centre of mass of electron and X_1..X_i).
With H_t = sum kinetic + sum_i V_i(|rho_i|) the Jacobi coordinates are independent, r = R + sum_i c_i rho_i with
c_i = M_i / m_{<=i}, m_{<=i} = 1 + M_1 + ... + M_i, reduced masses mu_i = m_{<i} M_i / m_{<=i}.  Every mode has a
positive spectral representation, so the trial carries its own continuation to real time.  N = 1 is twobody.py.

Families used in Sec. 16.6:
  A  two anharmonic modes                      V_i = (k_i/2) rho^2 (1 + a_i rho^2) / (1 + b_i rho^2)
  B  one anharmonic mode + K harmonic modes    a 'cloud' with a spread of frequencies (relaxation in the
                                               continuum limit)

Rigorous bound (augmentation, KL(Q_r||P*) <= KL(Q_rX || P* R)), R(X|r) = the harmonic chain with springs k0_i:
  beta F_pol <= sum_i [-ln Z_i + (3/2) ln(mu_i/M_i)] + ln Z_clamped + beta <sum_i (k0_i/2 rho_i^2 - V_i)>
                - (beta/4) int_0^beta du G_X(u) <|Delta r(u)|^2>  -  <S_int>,
  G_X(u) = sum_m g_m^2 D_{w_m}(u) / (2 w_m): clamped normal modes w_m of the reference chain and their couplings g_m.
Response: line spectrum of each mode, convolved over modes, with the free centre of mass as a Doppler/recoil line
(closed-form FHIP Gamma(Omega) as in twobody._gamma_spectral)."""
import numpy as np
from scipy.linalg import eigh_tridiagonal, eigh
from scipy.signal import fftconvolve
from scipy.special import roots_legendre, erf
import twobody as TB

NR = 1400                     # finite-difference error of the bound ~4e-5 (2e-4 at 700)
UG, UW = roots_legendre(48)


class Mode:
    def __init__(self, mu, k, a, b, beta, lmax=8, nstate=10, rmax=None):
        self.mu, self.k, self.a, self.b, self.beta = mu, k, a, b, beta
        v_soft = np.sqrt(k * min(1.0, a / b if b > 0 else 1.0) / mu)
        self.rmax = rmax or 10 / np.sqrt(mu * v_soft)
        self.r = np.linspace(self.rmax / NR, self.rmax, NR); h = self.r[1] - self.r[0]; self.h = h
        self.V = 0.5 * k * self.r ** 2 * (1 + a * self.r ** 2) / (1 + b * self.r ** 2)
        E, R, L = [], [], []
        for l in range(lmax + 1):
            d = 1 / (mu * h * h) + self.V + l * (l + 1) / (2 * mu * self.r ** 2)
            e = -np.ones(NR - 1) / (2 * mu * h * h)
            w, U = eigh_tridiagonal(d, e, select="i", select_range=(0, nstate - 1))
            for n in range(nstate):
                E.append(w[n]); R.append(U[:, n] / np.sqrt(h) / self.r); L.append(l)
        self.E, self.R, self.L = np.array(E), np.array(R), np.array(L)
        g = (2 * self.L + 1) * np.exp(-beta * (self.E - self.E.min()))
        self.lnZ = np.log(g.sum()) - beta * self.E.min()
        self.p = g / g.sum()
        self.occ = np.where(self.p > 1e-10)[0]
        self._ff = {}

    def avg(self, f):
        return sum(self.p[i] * np.sum((self.R[i] * self.r) ** 2 * f * self.h) for i in self.occ)

    def msd(self, u):
        """MSD per Cartesian component of the relative coordinate."""
        u = np.atleast_1d(u); out = np.zeros_like(u, dtype=float); r3 = self.r ** 3 * self.h
        for i in self.occ:
            for j in range(len(self.E)):
                dl = self.L[j] - self.L[i]
                if abs(dl) != 1:
                    continue
                ang = (self.L[i] + 1) / (2 * self.L[i] + 1) if dl == 1 else self.L[i] / (2 * self.L[i] + 1)
                d2 = np.sum(self.R[i] * self.R[j] * r3) ** 2 * ang / 3
                out += 2 * self.p[i] * d2 * (1 - np.exp(-(self.E[j] - self.E[i]) * u))
        return out

    def trk(self):
        """Thomas-Reiche-Kuhn sum rule, 2 mu sum p_i |x_ij|^2 (E_j - E_i) = 1 for a complete basis."""
        r3 = self.r ** 3 * self.h; tot = 0.0
        for i in self.occ:
            for j in range(len(self.E)):
                dl = self.L[j] - self.L[i]
                if abs(dl) != 1:
                    continue
                ang = (self.L[i] + 1) / (2 * self.L[i] + 1) if dl == 1 else self.L[i] / (2 * self.L[i] + 1)
                tot += self.p[i] * np.sum(self.R[i] * self.R[j] * r3) ** 2 * ang / 3 * (self.E[j] - self.E[i])
        return 2 * self.mu * tot

    def ff(self, kgrid, sub=8):
        """Form factors A[i_occ, j, k] = sum_m' |<i|e^{ik.rho}|j>|^2 (m-averaged over i), with the radial integrals on
        every sub-th grid point (Simpson-free trapezoid on smooth integrands) and one vectorised Bessel call per L."""
        key = (len(kgrid), float(kgrid[0]), float(kgrid[-1]))
        if key in self._ff:
            return self._ff[key]
        from sympy.physics.wigner import wigner_3j
        from scipy.special import spherical_jn
        kgrid = np.asarray(kgrid)
        rs = self.r[sub - 1::sub]; hs = self.h * sub
        Rs = self.R[:, sub - 1::sub]
        Lmax = 2 * int(self.L.max())
        kr = np.outer(kgrid, rs)
        jl = np.array([spherical_jn(Lq, kr) for Lq in range(Lmax + 1)])           # (L, k, r)
        occ = self.occ[self.p[self.occ] > 1e-8]
        A = np.zeros((len(occ), len(self.E), len(kgrid)))
        w3c = getattr(Mode, "_w3", {})
        for a_, i in enumerate(occ):
            li = self.L[i]
            for j in range(len(self.E)):
                lj = self.L[j]
                prod = Rs[i] * Rs[j] * rs * rs * hs
                tot = np.zeros(len(kgrid))
                for Lq in range(abs(li - lj), li + lj + 1, 2):
                    key3 = (li, Lq, lj)
                    if key3 not in w3c:
                        w3c[key3] = float(wigner_3j(li, Lq, lj, 0, 0, 0)) ** 2
                    w3 = w3c[key3]
                    if w3 == 0:
                        continue
                    I = jl[Lq] @ prod
                    tot += (2 * lj + 1) * (2 * Lq + 1) * w3 * I ** 2
                A[a_, j] = tot
        Mode._w3 = w3c
        self._ff[key] = (occ, A)
        return occ, A

    def phi(self, kgrid, u):
        """<e^{ik.Delta rho(u)}>, orientation averaged, (nu, nk); with the completeness of the truncated basis."""
        occ, A = self.ff(kgrid)
        out = np.zeros((len(u), len(kgrid)))
        for a_, i in enumerate(occ):
            for j in range(len(self.E)):
                if self.p[i] * A[a_, j].max() < 1e-14:
                    continue
                out += self.p[i] * np.exp(-(self.E[j] - self.E[i]) * np.asarray(u))[:, None] * A[a_, j][None, :]
        return out, A.sum(1).min(0)

    def lines(self, kgrid, Egrid):
        """Line spectrum L(k, E) on a uniform energy grid (weights per bin, sum over E = 1 where complete)."""
        occ, A = self.ff(kgrid)
        dE = Egrid[1] - Egrid[0]
        L = np.zeros((len(kgrid), len(Egrid)))
        for a_, i in enumerate(occ):
            for j in range(len(self.E)):
                w = self.p[i] * A[a_, j]
                if w.max() < 1e-12:
                    continue
                xpos = (self.E[j] - self.E[i] - Egrid[0]) / dE; i0 = int(np.floor(xpos)); f = xpos - i0
                if 0 <= i0 < len(Egrid) - 1:                       # linear (cloud-in-cell) split keeps the mean energy
                    L[:, i0] += (1 - f) * w; L[:, i0 + 1] += f * w
        return L


class HarmMode:
    """Harmonic relative coordinate (mass mu, spring k) in closed form; same interface as Mode."""
    def __init__(self, mu, k, beta):
        from scipy.special import ive
        self._ive = ive
        self.mu, self.k, self.beta = mu, k, beta
        self.w = np.sqrt(k / mu); self.n = 1 / np.expm1(beta * self.w)
        self.lnZ = -3 * np.log(2 * np.sinh(beta * self.w / 2))
        self.r = np.zeros(1); self.V = np.zeros(1)

    def avg(self, f):
        return 0.0                                   # only used for <k0 rho^2/2 - V>, zero since k0 = k

    def trk(self):
        return 1.0

    def msd(self, u):
        u = np.atleast_1d(u); n, w = self.n, self.w
        return ((n + 1) * (1 - np.exp(-w * u)) + n * (1 - np.exp(w * u))) / (self.mu * w)

    def phi(self, kgrid, u):
        return np.exp(-np.asarray(kgrid)[None, :] ** 2 * self.msd(u)[:, None] / 2), np.ones(len(kgrid))

    def line_list(self, kgrid, mmax=None, sym=False):
        """Lines at m w with weights e^{-a(2n+1)} I_m(2a sqrt(n(n+1))) e^{m beta w/2}, a = k^2/(2 mu w)."""
        kgrid = np.asarray(kgrid); n, w = self.n, self.w
        a = kgrid ** 2 / (2 * self.mu * w); z = 2 * a * np.sqrt(n * (n + 1))
        mmax = mmax or int(min(400, 10 + 3 * np.max(a * (2 * n + 1))))
        ms = np.arange(-mmax, mmax + 1)
        # e^{-a(2n+1)} I_m(z) = ive(m, z) e^{z - a(2n+1)}
        with np.errstate(divide="ignore"):
            lw = np.log(self._ive(ms[:, None], z[None, :])) + (z - a * (2 * n + 1))[None, :] + (0 if sym else 1) * ms[:, None] * self.beta * w / 2
        W = np.exp(np.minimum(lw, 50.0))
        W[~np.isfinite(lw)] = 0.0
        return ms * w, W

    def lines(self, kgrid, Egrid):
        E, W = self.line_list(kgrid)
        dE = Egrid[1] - Egrid[0]; L = np.zeros((len(kgrid), len(Egrid)))
        for e, wl in zip(E, W):
            xpos = (e - Egrid[0]) / dE; i0 = int(np.floor(xpos)); f = xpos - i0
            if 0 <= i0 < len(Egrid) - 1:
                L[:, i0] += (1 - f) * wl; L[:, i0 + 1] += f * wl
        return L


class Chain:
    """modes: list of (M_i, k_i, a_i, b_i); k0: reference springs (k0_i = k_i for harmonic modes)."""
    def __init__(self, modes, k0, beta, lmax=8, nstate=10):
        self.beta = beta
        self.M = np.array([m[0] for m in modes], float)
        mle = 1 + np.cumsum(self.M); mlt = mle - self.M
        self.mu = mlt * self.M / mle; self.c = self.M / mle; self.Mtot = mle[-1]
        self.modes = [Mode(mu, k, a, b, beta, lmax, nstate) if (a or b) else HarmMode(mu, k, beta)
                      for mu, (M, k, a, b) in zip(self.mu, modes)]
        self.k0 = np.array(k0, float); self.spec = modes

    # ------------------------------------------------------------------ clamped reference chain
    def clamped(self):
        N = len(self.M)
        # rho_i = alpha_i r + beta_i . X  (per Cartesian component)
        al = np.zeros(N); be = np.zeros((N, N))
        Rc = np.zeros(N + 1); Rc[0] = 1.0                          # R_{1..i} as coefficients of (r, X_1..X_N)
        Rc = np.zeros((N + 1,)); coef_r, coef_X = 1.0, np.zeros(N); m = 1.0
        for i in range(N):
            al[i] = coef_r; be[i] = coef_X.copy(); be[i, i] -= 1.0
            coef_r = (m * coef_r) / (m + self.M[i]); coef_X = (m * coef_X) / (m + self.M[i]); coef_X[i] += self.M[i] / (m + self.M[i])
            m += self.M[i]
        K = sum(self.k0[i] * np.outer(be[i], be[i]) for i in range(N))
        J = sum(self.k0[i] * al[i] * be[i] for i in range(N))
        Mi = 1 / np.sqrt(self.M)
        w2, e = eigh(Mi[:, None] * K * Mi[None, :])
        g = e.T @ (Mi * J)
        return np.sqrt(np.maximum(w2, 1e-14)), g

    # ------------------------------------------------------------------ electron MSD and correlator
    def W(self, u):
        u = np.atleast_1d(u)
        return u * (1 - u / self.beta) / self.Mtot + sum(c * c * m.msd(u) for c, m in zip(self.c, self.modes))

    def bound(self, alpha, nq=300, parts=False):
        beta = self.beta
        s = 0.5 * (UG + 1); ws = 0.5 * UW; u = beta / 2 * s * s; jac = beta * s
        # ln Z of anharmonic modes: grid errors in the (possibly large) zero-point energy are cancelled against the
        # harmonic reference (mu_i, k0_i) solved on the same grid, whose exact value is known
        lnZ = 0.0
        for m, k0 in zip(self.modes, self.k0):
            if isinstance(m, HarmMode):
                lnZ += m.lnZ
            else:
                ref = Mode(m.mu, k0, 0.0, 0.0, beta, int(m.L.max()), int(np.sum(m.L == 0)), rmax=m.rmax)
                w0 = np.sqrt(k0 / m.mu)
                if abs(ref.E.min() / (1.5 * w0) - 1) > 1e-3 or ref.rmax < 4 / np.sqrt(m.mu * w0):
                    return np.nan                      # reference spring not resolved on this grid
                lnZ += m.lnZ - ref.lnZ + HarmMode(m.mu, k0, beta).lnZ
        wm, g = self.clamped()
        lnZcl = -3 * np.sum(np.log(2 * np.sinh(beta * wm / 2)))
        mass = 1.5 * np.sum(np.log(self.mu / self.M))
        dV = sum((0.5 * (k0 - m.k) * 3 / (2 * m.mu * m.w) / np.tanh(beta * m.w / 2)) if isinstance(m, HarmMode)
                 else m.avg(0.5 * k0 * m.r ** 2 - m.V) for m, k0 in zip(self.modes, self.k0))
        W = self.W(u)
        GX = sum(gm * gm * np.cosh(w * (beta / 2 - u)) / np.sinh(w * beta / 2) / (2 * w) for gm, w in zip(g, wm))
        I_mem = 2 * np.sum(ws * jac * GX * 3 * W)
        qmax = 12 / np.sqrt(np.interp(0.02 * beta, u, W))
        q = np.linspace(0, 1, nq + 1)[1:] ** 2 * qmax; dq = np.gradient(q)
        Phi = np.exp(-q[None, :] ** 2 * (u * (1 - u / beta) / self.Mtot)[:, None] / 2)
        for c, m in zip(self.c, self.modes):
            ph, comp = m.phi(c * q, u)
            gauss = np.exp(-(c * q[None, :]) ** 2 * m.msd(u)[:, None] / 2)
            Phi = Phi * np.where((comp > 0.999)[None, :], ph, gauss)
        inv = np.sqrt(2 / (np.pi * W)) + 2 / np.pi * ((Phi - np.exp(-q[None, :] ** 2 * W[:, None] / 2)) * dq[None, :]).sum(1)
        I_ph = 2 * np.sum(ws * jac * np.cosh(beta / 2 - u) / np.sinh(beta / 2) * inv)
        Sph = alpha / (2 * np.sqrt(2)) * beta * I_ph
        if not np.isfinite(lnZ):
            return np.nan
        bF = -lnZ + mass + lnZcl + beta * dV - beta / 4 * I_mem - Sph
        if parts:
            return bF / beta, dict(lnZ=lnZ, mass=mass, lnZcl=lnZcl, dV=dV, mem=I_mem / 4, Sph=Sph / beta)
        return bF / beta

    # ------------------------------------------------------------------ FHIP memory function, closed form
    def gamma(self, alpha, Om, nq=300, dE=0.01, Emax=None):
        beta, M = self.beta, self.Mtot - 1
        nB = 1 / np.expm1(beta)
        qmax = 8 * np.sqrt(2 * (1 + M) * (1 + 2 / beta) + 4 * (1 + M) * float(np.max(Om)))
        q = np.linspace(1e-3, qmax, nq); dq = q[1] - q[0]
        Emax = Emax or float(np.max(Om)) + 30
        Eg = np.arange(-Emax, Emax + dE / 2, dE)
        L = None
        for c, m in zip(self.c, self.modes):
            Lm = m.lines(c * q, Eg)
            if L is None:
                L = Lm
            else:
                L = fftconvolve(L, Lm, mode="same", axes=1)
        kap = q ** 2 / (2 * beta * (1 + M)); rec = q ** 2 / (2 * (1 + M))
        pref = 2 * np.sqrt(2) * alpha / (3 * np.pi)

        sig = np.sqrt(2 * kap)[:, None]
        y = (Eg - 0.5 * (Eg[0] + Eg[-1]))[None, :]                        # centred kernel grid
        K = np.pi * (erf((y + dE / 2) / (np.sqrt(2) * sig)) - erf((y - dE / 2) / (np.sqrt(2) * sig))) / dE
        Cv = fftconvolve(L * (q ** 2 * dq)[:, None], K, mode="same", axes=1)   # Cv[q, n]: function of x = Eg[n]

        def St(Ov):
            out = np.zeros_like(Ov)
            for iq in range(len(q)):
                for amp, eps in ((nB + 1, 1.0), (nB, -1.0)):
                    out += amp * np.interp(Ov - eps - rec[iq], Eg, Cv[iq], left=0.0, right=0.0)
            return pref * out
        return (St(Om) - St(-Om)) / (4 * Om)


def _mode_lines(m, kgrid, sym=False):
    """Merged line list of a mode: energies dE_l and weights w_l(k) (sum_l w_l = completeness).
    sym=True returns w_l e^{-beta dE_l/2} (detailed-balance symmetric, safe on the contour)."""
    if isinstance(m, HarmMode):
        return m.line_list(kgrid, sym=sym)
    occ, A = m.ff(kgrid)
    Es, Ws = [], []
    for a_, i in enumerate(occ):
        for j in range(len(m.E)):
            w = m.p[i] * A[a_, j]
            if w.max() < 1e-12:
                continue
            Es.append(m.E[j] - m.E[i]); Ws.append(w)
    Es = np.array(Es); Ws = np.array(Ws)
    key = np.round(Es, 7); u, inv = np.unique(key, return_inverse=True)
    Wm = np.zeros((len(u), len(kgrid))); np.add.at(Wm, inv, Ws)
    if sym:
        Wm = Wm * np.exp(-m.beta * u / 2)[:, None]
    return u, Wm


def _mobility_contour(self, alpha, nq=240, X=None):
    """DC mobility from 1/mu = (beta/2) int_0^inf S(x - i beta/2) dx with the exact (unbinned) product correlator."""
    beta = self.beta
    Wh = float(self.W(np.array([beta / 2]))[0])
    X = X or max(60.0, 6 * beta, 30 * np.sqrt(beta * self.Mtot * Wh)); x = np.linspace(0, X, int(X * 40)); z = beta / 2 + 1j * x
    # the integrand lives at q ~ 1/sqrt(W(beta/2)) (electron spread), not at the heavy centre-of-mass scale
    qmax = 14 / np.sqrt(Wh)
    s = np.linspace(0, 1, nq + 1)[1:]; q = qmax * s ** 2; dq = 2 * qmax * s / nq
    Phi = np.exp(-q[None, :] ** 2 * (z * (1 - z / beta) / self.Mtot)[:, None] / 2)
    for c, m in zip(self.c, self.modes):
        E, Wl = _mode_lines(m, c * q, sym=True)               # e^{-zE} = e^{-beta E/2} e^{-ixE}
        Phi = Phi * (np.exp(-1j * np.outer(x, E)) @ Wl)
    S = (2 * np.cos(x) / np.sinh(beta / 2) * np.sqrt(2) * alpha / (3 * np.pi)) * (Phi * (q ** 2 * dq)[None, :]).sum(1).real
    return 1 / (beta / 2 * (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(S, x))


Chain.mobility = _mobility_contour
