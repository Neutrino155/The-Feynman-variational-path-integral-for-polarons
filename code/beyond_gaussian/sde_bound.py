"""Variational bound for the Frohlich polaron (T = 0) with a non-Gaussian trial path measure.

Trial (a controlled diffusion with a memory variable, Sec. 16 of the review):
    dr = f_theta(r - X) dtau + dW            (electron, unit diffusion as in the reference P)
    dX = w (r - X) dtau + sqrt(D) dW'        (memory/cloud coordinate; its reference is the same tracking law)
With the reference P (x) R_{X|r} whose r-marginal is free Brownian motion, Girsanov gives
    KL rate = (1/2) E|f(r - X)|^2,
and the Gibbs (Boue-Dupuis) inequality gives, per unit imaginary time,
    E_0 <= (1/2) E|f|^2 - (alpha/sqrt2) int_0^inf du e^{-u} E[1/|r(t+u) - r(t)|].
Linear f = -kappa rho with D = 0 and kappa = v - w reproduces Feynman's bound exactly; nonlinear f gives
non-Gaussian electron paths.  Expectations are estimated by simulation (Euler-Maruyama), with the free-particle
value alpha subtracted analytically as a control variate.

Drift families (radial, f = -rho_hat g(|rho|)):
  linear   g = kappa rho
  rational g = kappa rho (1 + a rho^2) / (1 + b rho^2)
  rbf      g = kinf rho + sum_k c_k rho exp(-rho^2 / 2 s_k^2)     (a small 'neural' radial basis)
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)

S_RBF = jnp.array([0.15, 0.3, 0.6, 1.2, 2.4])


def g_radial(rho, kind, p):
    if kind == "linear":
        return p["kappa"] * rho
    if kind == "rational":
        r2 = rho * rho
        return p["kappa"] * rho * (1 + p["a"] * r2) / (1 + p["b"] * r2)
    if kind == "rbf":
        return p["kinf"] * rho + jnp.sum(p["c"][None, :] * rho[:, None] * jnp.exp(-rho[:, None] ** 2 / (2 * S_RBF ** 2)), axis=1)
    raise ValueError(kind)


def drift(rv, kind, p):
    rho = jnp.sqrt(jnp.sum(rv * rv, axis=1) + 1e-30)
    return -(g_radial(rho, kind, p) / rho)[:, None] * rv


def energy(p, kind, alpha, key, nw=16384, dt=0.01, burn=8.0, seg=12.0, nseg=4):
    """Monte Carlo estimate of the bound and its standard error.
    nw walkers are equilibrated for `burn`, then each runs `nseg` consecutive segments of length `seg`; in
    each segment the attraction is accumulated from the segment's start point (lags u = dt..seg)."""
    nb, ns = int(burn / dt), int(seg / dt)
    w, D = p["w"], p["D"]
    kb, ks = jax.random.split(key)

    def step(carry, k):
        r, X = carry
        z = jax.random.normal(k, (2, nw, 3))
        f = drift(r - X, kind, p)
        return (r + f * dt + jnp.sqrt(dt) * z[0], X + w * (r - X) * dt + jnp.sqrt(D * dt) * z[1]), None
    (r, X), _ = jax.lax.scan(step, (jnp.zeros((nw, 3)), jnp.zeros((nw, 3))), jax.random.split(kb, nb))

    def segment(carry, kseg):
        r, X = carry
        r0 = r

        def step2(c, kk):
            r, X, W, n, acost, aatt = c
            z = jax.random.normal(kk, (2, nw, 3))
            f = drift(r - X, kind, p)
            dW = jnp.sqrt(dt) * z[0]
            r2 = r + f * dt + dW
            X2 = X + w * (r - X) * dt + jnp.sqrt(D * dt) * z[1]
            W2 = W + dW
            u = (n + 1) * dt
            wt = jnp.exp(-u) * dt * jnp.where(n == ns - 1, 0.5, 1.0)
            inv = 1.0 / jnp.sqrt(jnp.sum((r2 - r0) ** 2, axis=1)) - 1.0 / jnp.sqrt(jnp.sum(W2 ** 2, axis=1))
            return (r2, X2, W2, n + 1, acost + 0.5 * jnp.sum(f * f, axis=1) * dt, aatt + wt * inv), None
        z0 = jnp.zeros(nw)
        (r, X, _, _, acost, aatt), _ = jax.lax.scan(step2, (r, X, jnp.zeros_like(r), 0, z0, z0), jax.random.split(kseg, ns))
        return (r, X), (acost / (ns * dt), alpha + alpha / jnp.sqrt(2.0) * aatt)
    _, (cost, attr) = jax.lax.scan(segment, (r, X), jax.random.split(ks, nseg))
    e = cost - attr                                   # (nseg, nw)
    em = jnp.mean(e, axis=0)                          # walker means (segments are nearly independent)
    return jnp.mean(e), jnp.std(em) / jnp.sqrt(nw), jnp.mean(cost), jnp.mean(attr)


energy_jit = jax.jit(energy, static_argnames=("kind", "nw", "dt", "burn", "seg", "nseg"))


def feynman_linear_params(v, wF):
    return dict(kappa=v - wF, w=wF, D=0.0)
