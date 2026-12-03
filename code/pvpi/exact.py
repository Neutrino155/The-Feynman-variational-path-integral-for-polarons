"""Exact diagonalisation used as benchmarks.

holstein_ring(N, M, alpha, gamma, K=0): one electron on an N-site Holstein ring, momentum K, phonon
    configurations in the electron frame truncated at total occupation M (Lanczos, lowest state).
dimer_grand(beta, g, J=1, w0=1, mu=-2 g^2): grand potential of the half-filled spin-1/2 Holstein dimer.
"""
import numpy as np
from math import comb
from . import util  # noqa: F401
from ed import ed as _ring_ed                  # continuum_and_lattice/ed.py
from ed import configs                          # noqa: F401


def dim(N, M):
    return comb(N + M, M)


def holstein_ring(N, M, alpha, gamma, K=0.0):
    J = 1 / gamma; g = np.sqrt(2 * alpha / gamma)
    E, D = _ring_ed(N, M, g, J, 1.0, K)
    return E


def dimer_grand(beta, g, J=1.0, w0=1.0, mu=None, nph=60):
    import importlib.util, os
    spec = importlib.util.spec_from_file_location("op_ed", os.path.join(util.CODE, "open_problems", "ed.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    mu = -2 * g * g / w0 if mu is None else mu
    return m.exact_grand(beta, J, w0, g, mu, nph)[0]
