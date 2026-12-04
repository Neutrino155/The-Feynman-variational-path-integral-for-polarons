"""Rigorous finite-temperature variational bound for the reversible (Hamiltonian) two-body trial.

Trial on the joint paths (r, X):  H_t = p^2/2 + P^2/2M + V(rho),  rho = r - X  (twobody.TwoBody).
Its r-marginal has no closed-form action when V is anharmonic, so we use the augmentation bound
    KL(Q_r || P*) <= KL(Q_{rX} || P*(r) R(X|r)),
with R(X|r) the conditional law of a fictitious particle of the same mass M bound harmonically (stiffness k0) to the
electron path.  Then, per electron and without the free-electron part,
    beta F_pol <= -ln Z_rel[V] + ln Z_osc(M, k0) - (3/2) ln(1+M) + beta <k0 rho^2/2 - V(rho)>
                  - kappa beta int_0^beta du D_w0(u) <|r(u)-r(0)|^2>  -  <S_ph>,
    <S_ph> = (alpha / 2 sqrt2) beta int_0^beta du D_beta(u) <1/|r(u)-r(0)|>,
with w0 = sqrt(k0/M), D_w(u) = cosh(w(beta/2-|u|))/sinh(w beta/2).  kappa is fixed by the harmonic limit (V = k0 rho^2/2,
where R is the exact conditional and the bound is Feynman/Osaka's).  All averages are thermal sums over the trial's
eigenstates: the electron MSD and the density correlator <e^{iq.Delta r(u)}> are exact for the trial, not Gaussian."""
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
import twobody as TB

UG, UW = roots_legendre(48)


def _uquad(beta, f):
    """int_0^{beta/2} f(u) du with u = (beta/2) s^2 (handles the u^{-1/2} endpoint)."""
    s = 0.5 * (UG + 1); ws = 0.5 * UW
    u = beta / 2 * s * s
    return np.sum(ws * beta * s * f(u)), u


def bound(M, k, a, b, k0, beta, alpha, nq=300, tb=None, return_parts=False):
    tb = tb or TB.TwoBody(M, k, a, b, beta, lmax=8, nstate=10)
    E, p, L = tb.E, tb.p, tb.L
    g = (2 * L + 1) * np.exp(-beta * (E - E.min()))
    lnZrel = np.log(g.sum()) - beta * E.min()
    w0 = np.sqrt(k0 / M)
    lnZosc = -3 * np.log(2 * np.sinh(beta * w0 / 2))
    r = tb.r; h = tb.h
    V = 0.5 * k * r ** 2 * (1 + a * r ** 2) / (1 + b * r ** 2)
    occ = np.where(p > 1e-12)[0]
    avg = lambda f: sum(p[i] * np.sum((tb.R[i] * r) ** 2 * f * h) for i in occ)
    dV = avg(0.5 * k0 * r ** 2 - V)
    # electron MSD (3 components) and <1/|Delta r|> from the trial's density correlator
    D = lambda u, w: np.cosh(w * (beta / 2 - u)) / np.sinh(w * beta / 2)
    _, u = _uquad(beta, lambda u: u)
    W3 = 3 * tb.msd(u)
    qmax = 12 / np.sqrt(np.interp(0.02 * beta, u, W3) / 3)
    q = np.linspace(0, 1, nq + 1)[1:] ** 2 * qmax                     # dense near q = 0
    dq = np.gradient(q)
    occ2, A = tb.formfactors(tb.c * q)
    cm = u * (1 - u / beta) / (1 + tb.M)
    rel = np.zeros((len(u), len(q)))
    for a_, i in enumerate(occ2):
        for j in range(len(E)):
            if p[i] * A[a_, j].max() < 1e-14:
                continue
            rel += p[i] * np.exp(-(E[j] - E[i]) * u)[:, None] * A[a_, j][None, :]
    Phi = rel * np.exp(-q[None, :] ** 2 * cm[:, None] / 2)            # <e^{iq.Delta r(u)}>, orientation averaged
    # <1/|Delta r(u)|>: Gaussian with the trial's own MSD analytically, plus the (small, smooth) non-Gaussian remainder
    Wc = W3 / 3
    # the truncated eigenbasis is complete only up to a maximum momentum transfer; beyond it (short times, large q)
    # the motion is free and Gaussian to high accuracy, so the remainder is set to zero there
    comp = A.sum(1).min(0)
    Phi = np.where((comp > 0.999)[None, :], Phi, np.exp(-q[None, :] ** 2 * Wc[:, None] / 2))
    inv = np.sqrt(2 / (np.pi * Wc)) + 2 / np.pi * ((Phi - np.exp(-q[None, :] ** 2 * Wc[:, None] / 2)) * dq[None, :]).sum(1)
    s = 0.5 * (UG + 1); ws = 0.5 * UW; jac = beta * s
    I_mem = 2 * np.sum(ws * jac * D(u, w0) * W3)                       # int_0^beta D_w0 <|Dr|^2>
    I_ph = 2 * np.sum(ws * jac * D(u, 1.0) * inv)                      # int_0^beta D_beta <1/|Dr|>
    kappa = k0 * w0 / 8
    Sph = alpha / (2 * np.sqrt(2)) * beta * I_ph
    bF = -lnZrel + lnZosc - 1.5 * np.log(1 + M) + beta * dV - kappa * beta * I_mem - Sph
    if return_parts:
        return bF / beta, dict(lnZrel=lnZrel, lnZosc=lnZosc, dV=dV, I_mem=I_mem, I_ph=I_ph, Sph=Sph)
    return bF / beta
