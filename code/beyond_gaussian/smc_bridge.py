"""Finite-temperature free energy and imaginary-time correlations of the Frohlich polaron by guided-bridge SMC.

Target (per Cartesian electron, polaronic part, volume term removed):
    Z_pol(beta) = E_BB[exp S[r]],   S = (alpha / 2 sqrt2) iint_[0,beta]^2 D_beta(t-s) / |r(t) - r(s)|,
    D_beta(u) = cosh(beta/2 - |u|) / sinh(beta/2),     F_pol = -(1/beta) ln Z_pol,
with BB the 3D Brownian bridge from 0 to 0 on [0, beta] (unit diffusion).  F_pol is the quantity bounded by
the Osaka/Feynman variational free energy without F_free.

Proposal (guided bridge):  dr = [f(r - X) - r/(beta - t)] dt + dW,  dX = w (r - X) dt.
The pinning drift -r/(beta - t) is the Brownian bridge's own; relative to BB the extra drift f costs
d ln(dBB/dQ) = -f.dW - |f|^2 dt/2 (Girsanov).  dS(t) = (alpha/sqrt2) dt sum_{s<t} D_beta(t-s) dt / |r(t)-r(s)|.
Walkers are resampled every R steps; ln Z accumulates ln mean(w).  A path-independent short-time correction
(continuum minus discrete value for the free bridge) removes the leading discretisation error.
Also returns the imaginary-time mean-square displacement W(tau) of the final (ancestral) population, averaged
over time origins.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
import jax, jax.numpy as jnp
from functools import partial
from smc import force


def Dbeta(u, beta):
    return np.cosh(beta / 2 - np.abs(u)) / np.sinh(beta / 2)


@partial(jax.jit, static_argnames=("N", "nsteps", "R"))
def run_bridge(key, c, s, w, alpha, beta, N=8192, nsteps=1000, R=25):
    dt = beta / nsteps
    f32 = jnp.float32
    lags = dt * jnp.arange(1, nsteps + 1, dtype=f32)
    kern = (alpha / jnp.sqrt(2.0)) * dt * dt * jnp.cosh(beta / 2 - lags) / jnp.sinh(beta / 2)      # by lag (steps)
    r = jnp.zeros((N, 3), f32); X = jnp.zeros((N, 3), f32)
    hist = jnp.zeros((N, nsteps + 1, 3), f32)
    idx = jnp.arange(nsteps + 1)

    def step(carry, inp):
        r, X, hist, lw = carry
        k, t = inp
        tau = t * dt
        hist = hist.at[:, t, :].set(r)
        dW = jnp.sqrt(dt) * jax.random.normal(k, (N, 3), f32)
        f = force(r - X, c, s)
        pin = -r / (beta - tau)
        r2 = r + (f + pin) * dt + dW
        r2 = jnp.where(t == nsteps - 1, jnp.zeros_like(r2), r2)       # exact pinning at the last step
        X2 = X + w * (r - X) * dt
        lag = t + 1 - idx                                               # steps between r(t+1) and slot
        wk = jnp.where((lag >= 1) & (lag <= t + 1) & (lag < nsteps), kern[jnp.clip(lag - 1, 0, nsteps - 1)], 0.0)
        d = jnp.sqrt(jnp.sum((r2[:, None, :] - hist) ** 2, axis=2) + 1e-12)
        dS = jnp.sum(wk[None, :] / d, axis=1)
        dlw = dS - jnp.sum(f * dW, axis=1) - 0.5 * jnp.sum(f * f, axis=1) * dt
        return (r2, X2, hist, lw + dlw), None

    def block(carry, inp):
        r, X, hist = carry
        kb, b = inp
        k1, k2 = jax.random.split(kb)
        ts = b * R + jnp.arange(R)
        (r, X, hist, lw), _ = jax.lax.scan(step, (r, X, hist, jnp.zeros(N, f32)), (jax.random.split(k1, R), ts))
        m = jnp.max(lw)
        wts = jnp.exp(lw - m)
        lnmean = m + jnp.log(jnp.mean(wts))
        p = wts / jnp.sum(wts)
        ess = 1.0 / jnp.sum(p * p) / N
        u = (jax.random.uniform(k2) + jnp.arange(N)) / N
        ii = jnp.clip(jnp.searchsorted(jnp.cumsum(p), u), 0, N - 1)
        return (r[ii], X[ii], hist[ii]), (lnmean, ess)

    nb = nsteps // R
    (r, X, hist), (lnm, ess) = jax.lax.scan(block, (r, X, hist), (jax.random.split(key, nb), jnp.arange(nb)))
    hist = hist.at[:, nsteps, :].set(r)
    return jnp.sum(lnm), ess, hist


def short_time_correction(alpha, beta, nsteps):
    """(continuum - discrete) expected attraction of the free bridge, divided by beta (per unit time)."""
    from scipy.integrate import quad
    dt = beta / nsteps
    g0 = lambda u: u * (1 - u / beta)
    # continuum: (alpha/sqrt2) int_0^beta dt int_0^t ds D(t-s) sqrt(2/(pi g0(t-s))) = (alpha/sqrt2) int_0^beta (beta-u) D(u) sqrt(2/(pi g0(u))) du
    cont = alpha / np.sqrt(2) * quad(lambda u: (beta - u) * Dbeta(u, beta) * np.sqrt(2 / (np.pi * g0(u))), 0, beta, limit=400,
                                     points=[dt, 1.0])[0]
    k = np.arange(1, nsteps)          # lags 1..nsteps-1 (lag nsteps would pair the pinned end points)
    u = k * dt
    disc = alpha / np.sqrt(2) * np.sum((nsteps - k) * dt * dt * Dbeta(u, beta) * np.sqrt(2 / (np.pi * g0(u))))
    return (cont - disc) / beta


def free_energy(key, c, s, w, alpha, beta, N=8192, nsteps=1000, R=25):
    lnZ, ess, hist = run_bridge(key, jnp.asarray(c, jnp.float32), jnp.asarray(s, jnp.float32), float(w), float(alpha),
                                float(beta), N=N, nsteps=nsteps, R=R)
    F = -float(lnZ) / beta - short_time_correction(alpha, beta, nsteps)
    return F, float(np.mean(np.asarray(ess))), hist


def msd_from_hist(hist, beta, nlag=64):
    """W(tau) per Cartesian component, averaged over walkers and time origins (periodic paths)."""
    h = np.asarray(hist, np.float64)[:, :-1, :]          # drop the duplicated end point
    n = h.shape[1]
    lags = np.unique(np.linspace(1, n // 2, nlag).astype(int))
    W = np.array([np.mean((np.roll(h, -k, axis=1) - h) ** 2) for k in lags])
    return lags * beta / n, W
