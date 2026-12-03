"""Sequential Monte Carlo for the T = 0 Frohlich polaron, guided by a learned diffusion trial, and
drift regression on the resampled paths (bootstrapped importance sampling).

Target:  Z(beta) = E_P[exp S[r]],  S = (alpha / 2 sqrt2) iint_[0,beta]^2 e^{-|t-s|} / |r(t) - r(s)|,
P = Brownian motion (unit diffusion).  E_0 = -lim (1/beta) ln Z(beta).
Guide:   dr = f(r - X) dt + dW,  dX = w (r - X) dt   (radial force f = -rho_hat g(rho), RBF expansion).
Weights: d ln w = dS - f . dW - |f|^2 dt / 2   (Girsanov, Ito), with
         dS = (alpha / sqrt2) dt * sum_{lags} e^{-lag} / |r(t) - r(t - lag)| dt   over a window of length WIN.
Every R steps walkers are resampled (systematic); ln Z accumulates ln mean(w).

Estimators (per unit imaginary time, after burn-in):
  E_smc     = -d ln Z / d beta          (SMC normalising constant; upper bound on E_0 in expectation, tightens with N)
  E_jensen  = -E_Q[d ln w] / dt         (the rigorous Jensen/Gibbs bound of the guide alone)
Training data: (rho, dr) pairs from the stored, resampled path histories at lags beyond the filtering front, which
approximate the polaron path measure Q*; regressing dr/dt on the force basis is forward-KL (cross-entropy)
training of the guide within the linear-in-parameters family.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
import jax, jax.numpy as jnp
from functools import partial


def basis(rho, s):
    """Radial basis for g(rho): [rho, rho e^{-rho^2/2 s_k^2}]  -> (N, K+1)."""
    return jnp.concatenate([rho[:, None], rho[:, None] * jnp.exp(-rho[:, None] ** 2 / (2 * s[None, :] ** 2))], axis=1)


def force(rv, c, s):
    rho = jnp.sqrt(jnp.sum(rv * rv, axis=1) + 1e-12)
    g = basis(rho, s) @ c
    return -(g / rho)[:, None] * rv


@partial(jax.jit, static_argnames=("N", "dt", "win", "R", "nblocks"))
def run(key, c, s, w, alpha, N=8192, dt=0.01, win=10.0, R=50, nblocks=60):
    """Run nblocks resampling blocks of R steps each. Returns per-block ln mean(w), summed mean ln-w increment,
    ESS fraction, and the final population's circular history buffers (r, X) with the write position."""
    L = int(win / dt)
    f32 = jnp.float32
    kern = (alpha / jnp.sqrt(2.0)) * dt * dt * jnp.exp(-dt * jnp.arange(1, L + 1, dtype=f32))   # by lag (steps)
    r = jnp.zeros((N, 3), f32); X = jnp.zeros((N, 3), f32)
    hr = jnp.zeros((N, L, 3), f32); hX = jnp.zeros((N, L, 3), f32)
    slots = jnp.arange(L)

    def step(carry, k):
        r, X, hr, hX, lw, t = carry
        pos = t % L
        hr = hr.at[:, pos, :].set(r); hX = hX.at[:, pos, :].set(X)         # slot pos = r(t)
        dW = jnp.sqrt(dt) * jax.random.normal(k, (N, 3), f32)
        f = force(r - X, c, s)
        r2 = r + f * dt + dW
        X2 = X + w * (r - X) * dt
        lag = (pos - slots) % L + 1                                          # steps between r(t+dt) and slot
        wk = jnp.where(lag <= t + 1, kern[lag - 1], 0.0)
        d = jnp.sqrt(jnp.sum((r2[:, None, :] - hr) ** 2, axis=2) + 1e-12)
        dS = jnp.sum(wk[None, :] / d, axis=1)
        dlw = dS - jnp.sum(f * dW, axis=1) - 0.5 * jnp.sum(f * f, axis=1) * dt
        return (r2, X2, hr, hX, lw + dlw, t + 1), jnp.mean(dlw)

    def block(carry, kb):
        r, X, hr, hX, t = carry
        k1, k2 = jax.random.split(kb)
        (r, X, hr, hX, lw, t), dmean = jax.lax.scan(step, (r, X, hr, hX, jnp.zeros(N, f32), t), jax.random.split(k1, R))
        m = jnp.max(lw)
        wts = jnp.exp(lw - m)
        lnmean = m + jnp.log(jnp.mean(wts))
        p = wts / jnp.sum(wts)
        ess = 1.0 / jnp.sum(p * p) / N
        u = (jax.random.uniform(k2) + jnp.arange(N)) / N
        idx = jnp.clip(jnp.searchsorted(jnp.cumsum(p), u), 0, N - 1)
        return (r[idx], X[idx], hr[idx], hX[idx], t), (lnmean, jnp.sum(dmean), ess)

    (r, X, hr, hX, t), (lnm, dsum, ess) = jax.lax.scan(block, (r, X, hr, hX, 0), jax.random.split(key, nblocks))
    return lnm, dsum, ess, hr, hX, t


def short_time_correction(alpha, dt, win):
    """Continuum minus discrete free-particle attraction per unit time: the lag sum misses the integrable
    u^{-1/2} singularity at short lags.  Adding it removes the leading O(sqrt dt) discretisation error."""
    from scipy.special import gammainc
    cont = alpha * gammainc(0.5, win)                                   # (alpha/sqrt2) int_0^win e^-u sqrt(2/pi u) du
    k = np.arange(1, int(win / dt) + 1)
    disc = alpha / np.sqrt(2) * np.sum(dt * np.exp(-k * dt) * np.sqrt(2 / (np.pi * k * dt)))
    return cont - disc


def estimates(lnm, dsum, R, dt, burn_blocks, alpha=None, win=10.0):
    T = R * dt
    corr = short_time_correction(alpha, dt, win) if alpha is not None else 0.0
    E_smc = -np.asarray(lnm[burn_blocks:], np.float64) / T - corr
    E_j = -np.asarray(dsum[burn_blocks:], np.float64) / T - corr
    nb = len(E_smc)
    # batch means for errors
    def bm(x, nbatch=10):
        b = np.array_split(x, nbatch)
        m = np.array([bb.mean() for bb in b])
        return x.mean(), m.std(ddof=1) / np.sqrt(len(m))
    return bm(E_smc), bm(E_j)


def regression_data(hr, hX, t, dt, lag_lo, lag_hi, stride=5):
    """(rho, dr) pairs from the circular history buffers between lags lag_lo and lag_hi (time units)
    before the last written slot (which holds r(t-1))."""
    hr = np.asarray(hr, np.float64); hX = np.asarray(hX, np.float64)
    L = hr.shape[1]; last = (int(t) - 1) % L
    ks = np.arange(int(lag_lo / dt), int(lag_hi / dt), stride)
    later = (last - ks) % L; earlier = (last - ks - 1) % L
    rho = hr[:, earlier, :] - hX[:, earlier, :]
    dr = hr[:, later, :] - hr[:, earlier, :]
    return rho.reshape(-1, 3), dr.reshape(-1, 3)


def fit_force(rho, dr, s, dt, ridge=1e-6):
    """Forward-KL fit of the radial force: minimise sum |dr - f(rho) dt|^2 over linear coefficients c."""
    rr = np.sqrt((rho ** 2).sum(1)) + 1e-12
    B = np.asarray(basis(jnp.asarray(rr), jnp.asarray(s)), np.float64)          # (M, K+1), g = B c
    u = rho / rr[:, None]
    # f = -u g  ->  dr ~ -u (B c) dt + noise ; project on radial direction: y = -(dr . u)/dt
    y = -(dr * u).sum(1) / dt
    A = B.T @ B + ridge * len(y) * np.eye(B.shape[1])
    return np.linalg.solve(A, B.T @ y)
