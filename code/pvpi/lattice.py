"""Jump-process bounds for the tight-binding Holstein model (wrappers around the review's routines).

E_T1 / solve_T1   renormalised walk (Trial I), any dimension n
E_mem / solve_mem memory walk (Trial III), any dimension n
strong_coupling   strong-coupling perturbation theory in J (Lang-Firsov + virtual hops), n = 1
second_order      Rayleigh-Schroedinger second order, n = 1
All energies include the band bottom -2nJ; units hbar omega_0 = 1, J = 1/gamma, g^2 = 2 n alpha_H / gamma.
"""
import numpy as np
from scipy.special import expi
from . import util  # noqa: F401  (puts continuum_and_lattice on sys.path)
from lattice import E_T1, solve_T1, E_mem  # noqa: E402,F401
from scipy.optimize import minimize


def E_mem_safe(p, alpha, gamma, n):
    """Memory-walk bound with a guard: rates outside [1e-8, 1e4] J or a non-finite value are rejected
    (the unguarded optimiser can run into a singular resolvent and report -inf)."""
    if np.any(np.abs(p) > 18):
        return 1e9
    e = E_mem(p, alpha, gamma, n)
    return e if np.isfinite(e) else 1e9


def solve_mem(alpha, gamma, n, Jp):
    best = None
    for lbf in (1, 3, 10, 30):
        for kf in (0.03, 0.3, 1, 3):
            for lff in (1, 0.3):
                p0 = np.log([max(Jp, 1e-6), max(Jp, 1e-6) * lbf, max(Jp, 1e-6) * lff, kf])
                r = minimize(lambda p: E_mem_safe(p, alpha, gamma, n), p0, method="Nelder-Mead",
                             options=dict(xatol=1e-9, fatol=1e-12, maxiter=6000, maxfev=6000))
                if best is None or r.fun < best.fun:
                    best = r
    return np.exp(best.x), best.fun


def second_order(alpha, gamma):
    J = 1 / gamma; g2 = 2 * alpha / gamma
    return -2 * J - g2 / np.sqrt(1 + 4 * J)


def strong_coupling(alpha, gamma):
    J = 1 / gamma; g2 = 2 * alpha / gamma; x = 2 * g2
    s = expi(x) - np.euler_gamma - np.log(x)              # sum_m x^m/(m m!)
    return -g2 - 2 * J * np.exp(-g2) - 2 * J * J * np.exp(-x) * s


def second_order_n(alpha, gamma, n):
    """Second-order Rayleigh-Schroedinger energy in n dimensions (Brillouin-zone average)."""
    from lattice import eg
    J = 1 / gamma; g2 = 2 * n * alpha / gamma
    return -2 * n * J - g2 * np.mean(1 / (1 + J * eg(n)))


def strong_coupling_n(alpha, gamma, n):
    J = 1 / gamma; g2 = 2 * n * alpha / gamma; x = 2 * g2
    s = expi(x) - np.euler_gamma - np.log(x)
    return -g2 - 2 * n * J * np.exp(-g2) - 2 * n * J * J * np.exp(-x) * s
