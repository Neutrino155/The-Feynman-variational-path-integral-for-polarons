"""Shared plotting style and output folder for the figures added in the December 2026 revision."""
import os
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "figs"))   # repository figs/ folder


def apply_style():
    """Same style as the rest of the paper (pvpi.util.style)."""
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from pvpi.util import style
    style()
