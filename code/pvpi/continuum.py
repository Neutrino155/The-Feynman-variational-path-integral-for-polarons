"""Continuum (Frohlich-type) polaron: Feynman/Osaka bound, mass, FHIP response.

Notation follows the review: F_var = F_0 - <S_0,int>_0/beta + <S_int>_0/beta, trial MSD G(u),
memory function chi(Omega), Gamma = -Im chi, force correlation S(t).  `modes` is a list of
(alpha_j, omega_j) in units of the reference frequency; a single Frohlich mode is [(alpha, 1)].
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from .util import trapz


# ----------------------------------------------------------------------------- trial correlations
def G_imag(u, v, w, beta):
    """Trial MSD per component in imaginary time, Eq. (GF)."""
    if np.isinf(beta):
        return (w / v) ** 2 * u + (v * v - w * w) / v ** 3 * (1 - np.exp(-v * u))
    Y = (1 + np.exp(-v * beta) - np.exp(-v * u) - np.exp(-v * (beta - u))) / (1 - np.exp(-v * beta))
    return (w / v) ** 2 * u * (1 - u / beta) + (v * v - w * w) / v ** 3 * Y


def G_contour(x, v, w, beta):
    """G on the line t = x - i beta/2 (real, even in x)."""
    R = (v * v - w * w) / (w * w * v)
    a2 = beta ** 2 / 4 + R * beta / np.tanh(beta * v / 2)
    b = R * beta / np.sinh(beta * v / 2)
    return (w * w / (v * v * beta)) * (x * x + a2 - b * np.cos(v * x))


def G_real(t, v, w, beta):
    it = 1j * t
    if np.isinf(beta):
        return (w / v) ** 2 * it + (v * v - w * w) / v ** 3 * (1 - np.exp(-v * it))
    return ((w / v) ** 2 * it * (1 - it / beta)
            + (v * v - w * w) / v ** 3 * (np.cosh(v * beta / 2) - np.cosh(v * (beta / 2 - it))) / np.sinh(v * beta / 2))


# ----------------------------------------------------------------------------- variational free energy
def _logsinh(x):
    return x + np.log1p(-np.exp(-2 * x)) - np.log(2)


def terms(v, w, beta, modes, d=3, free=False):
    """Return (F_0, <S_0,int>_0/beta, <S_int>_0/beta). F_0 without F_free unless free=True."""
    if np.isinf(beta):
        F0 = d / 2 * (v - w)
        S0 = d / 4 * (v * v - w * w) / v
        Si = 0.0
        for a, om in modes:
            Si -= a * om ** 1.5 / np.sqrt(np.pi) * quad(
                lambda u: np.exp(-om * u) / np.sqrt(G_imag(u, v, w, beta)), 0, np.inf, limit=400)[0]
        return F0, S0, Si
    F0 = d / beta * (_logsinh(v * beta / 2) - _logsinh(w * beta / 2) - np.log(v / w))
    if free:
        F0 += d / (2 * beta) * np.log(2 * np.pi * beta)
    S0 = d / 4 * (v * v - w * w) / v * (1 / np.tanh(v * beta / 2) - 2 / (v * beta))
    Si = 0.0
    for a, om in modes:
        Si -= a * om ** 1.5 / np.sqrt(np.pi) * quad(
            lambda u: (np.exp(-om * u) + np.exp(-om * (beta - u))) / (1 - np.exp(-om * beta)) / np.sqrt(G_imag(u, v, w, beta)),
            0, beta / 2, limit=400)[0]
    return F0, S0, Si


def F_var(v, w, beta, modes, d=3):
    F0, S0, Si = terms(v, w, beta, modes, d)
    return F0 - S0 + Si


def solve(beta, modes, x0=None, d=3):
    """Minimise F_var over (v, w), v > w > 0.  Several starts guard against the weak/strong branches.
    Returns (v, w, F)."""
    atot = sum(a for a, _ in modes)
    starts = [(3.4, 3.0), (max(4 * atot ** 2 / (9 * np.pi), 4.0), 1.1)]
    if x0 is not None:
        starts.insert(0, tuple(x0))

    def f(p):
        dv, w = np.exp(p)
        return F_var(w + dv, w, beta, modes, d)
    best = None
    for v0, w0 in starts:
        r = minimize(f, np.log([max(v0 - w0, 1e-3), w0]), method="Nelder-Mead",
                     options=dict(xatol=1e-10, fatol=1e-13, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    dv, w = np.exp(best.x)
    return w + dv, w, best.fun


def mass_T0(v, w, alpha):
    """Feynman's polaron mass at T = 0 (single mode)."""
    I = quad(lambda t: t * t * np.exp(-t) / (w * w * t + (v * v - w * w) / v * (1 - np.exp(-v * t))) ** 1.5,
             0, np.inf, limit=400)[0]
    return 1 + alpha * v ** 3 / (3 * np.sqrt(np.pi)) * I


# ----------------------------------------------------------------------------- response
def S_contour(x, v, w, beta, modes):
    G = G_contour(x, v, w, beta)
    s = np.zeros_like(x)
    for a, om in modes:
        s += 2 * a * om ** 1.5 / (3 * np.sqrt(np.pi)) * np.cos(om * x) / np.sinh(beta * om / 2)
    return s * G ** -1.5


def J_series(Om, a2, b, v, kmax=400, tol=1e-15):
    """int_0^inf cos(Om x) (x^2 + a2 - b cos(v x))^{-3/2} dx by the binomial series in b cos(v x)/(x^2+a2):
    (x^2+a2-b cos vx)^{-3/2} = sum_k (3/2)_k/k! b^k cos^k(vx) (x^2+a2)^{-3/2-k}, with
    int_0^inf cos(W x)(x^2+a2)^{-k-3/2} dx = sqrt(pi)/Gamma(k+3/2) (W/2a)^{k+1} K_{k+1}(a W).
    Converges for b < a2 (always true for the Feynman trial); no oscillatory cancellation, so it is
    accurate at low temperature where the direct quadrature is not."""
    from scipy.special import kve, gammaln
    a = np.sqrt(a2)
    tot = 0.0
    lb = np.log(b) if b > 0 else -np.inf

    def base(W, k):            # int_0^inf cos(W x)(x^2+a2)^{-k-3/2} dx, W >= 0
        if W < 1e-12:
            return np.exp(0.5 * np.log(np.pi) + gammaln(k + 1) - gammaln(k + 1.5) - (2 * k + 2) * np.log(a)) / 2
        lz = np.log(a * W)
        val = kve(k + 1, a * W)
        if val == 0 or not np.isfinite(val):
            return 0.0
        return np.exp(0.5 * np.log(np.pi) - gammaln(k + 1.5) + (k + 1) * np.log(W / (2 * a))
                      + np.log(val) - a * W)
    from math import comb
    for k in range(kmax + 1):
        lc = gammaln(k + 1.5) - gammaln(1.5) - gammaln(k + 1) + (k * lb if k else 0.0) - k * np.log(2)
        if k and lb == -np.inf:
            break
        inner = 0.0
        for j in range(k + 1):                       # cos^k = 2^-k sum_j C(k,j) cos((k-2j) v x)
            m = k - 2 * j
            inner += comb(k, j) * 0.5 * (base(abs(Om + m * v), k) + base(abs(Om - m * v), k))
        term = np.exp(lc) * inner
        tot += term
        if k > 3 and abs(term) < tol * abs(tot):
            break
    return tot


def mobility(v, w, beta, modes, X=None, n=None):
    """DC mobility, 1/mu = (beta/2) int_0^inf S(x - i beta/2) dx, from the convergent Bessel series
    (J_series); falls back to quadrature when b/a2 is close to 1 (very high temperature)."""
    R = (v * v - w * w) / (w * w * v)
    a2 = beta ** 2 / 4 + R * beta / np.tanh(beta * v / 2)
    b = R * beta / np.sinh(beta * v / 2) if beta * v < 1400 else 0.0
    if b / a2 > 0.6:
        return mobility_quad(v, w, beta, modes, X, n)
    pref = (w * w / (v * v * beta)) ** -1.5
    I = 0.0
    for al, om in modes:
        I += 2 * al * om ** 1.5 / (3 * np.sqrt(np.pi)) / np.sinh(beta * om / 2) * pref * J_series(om, a2, b, v)
    return 1 / (beta / 2 * I)


def mobility_quad(v, w, beta, modes, X=None, n=None):
    """DC mobility from the contour form, 1/mu = (beta/2) int_0^inf S(x - i beta/2) dx.
    Integrated on a grid with an analytic x^-3 tail correction."""
    vmax = max([v] + [om for _, om in modes])
    X = X or max(400.0, 60 * beta)
    n = n or int(X * vmax * 40) + 1
    x = np.linspace(0, X, n)
    I = trapz(S_contour(x, v, w, beta, modes), x)
    return 1 / (beta / 2 * I)


def chi_direct(Om, v, w, beta, modes, Tmax=400.0, dt=0.002):
    """Memory function chi(Omega) = (1/Omega) int_0^inf (e^{i Omega t}-1) Im S(t) dt by direct real-time
    integration (diagnostic; slower and less accurate than the contour form)."""
    s = np.linspace(0, 1, 4001)[1:]
    t1 = s ** 2; w1 = np.gradient(t1)
    t2 = np.arange(1 + dt, Tmax, dt); w2 = np.full_like(t2, dt)
    t = np.concatenate([t1, t2]); wt = np.concatenate([w1, w2])
    G = G_real(t, v, w, beta)
    lg = np.log(np.abs(G)) + 1j * np.unwrap(np.angle(G))
    Gm = np.exp(-1.5 * lg)
    S = np.zeros_like(Gm)
    for a, om in modes:
        D = np.exp(-om * 1j * t) if np.isinf(beta) else np.cosh(om * (beta / 2 - 1j * t)) / np.sinh(om * beta / 2)
        S += 2 * a * om ** 1.5 / (3 * np.sqrt(np.pi)) * D * Gm
    ImS = S.imag * wt
    Om = np.atleast_1d(Om)
    return np.array([np.sum((np.exp(1j * O * t) - 1) * ImS) / O for O in Om])


def gamma_contour(Om, v, w, beta, modes, X=None):
    """Gamma(Omega) = sinh(beta Omega/2)/Omega int_0^inf cos(Omega x) S(x - i beta/2) dx."""
    vmax = max([v] + [om for _, om in modes] + [float(np.max(Om))])
    X = X or max(400.0, 60 * beta)
    x = np.linspace(0, X, int(X * vmax * 40) + 1)
    S = S_contour(x, v, w, beta, modes)
    Om = np.atleast_1d(Om)
    return np.array([np.sinh(beta * O / 2) / O * trapz(np.cos(O * x) * S, x) for O in Om])
