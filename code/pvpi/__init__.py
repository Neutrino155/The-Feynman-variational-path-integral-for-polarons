"""pvpi: shared library for the Feynman variational path-integral review.

Modules
  continuum  Feynman/Osaka bound, mass, FHIP mobility and spectra (Frohlich, multimode, parabolic Holstein)
  lattice    jump-process bounds for the tight-binding Holstein model (renormalised, memory, reversible walks)
  exact      exact diagonalisation: Holstein ring (one electron), half-filled spin-1/2 Holstein dimer
  util       paths, parallel map, cached results with metadata, plotting style

Everything is in polaron units (hbar = omega_0 = 1; m_0 = 1 in the continuum, J = 1/gamma on the lattice).
"""
from . import util  # noqa: F401
