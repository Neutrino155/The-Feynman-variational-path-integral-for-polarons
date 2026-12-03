"""Shared plotting style and output folder for the figures added in the December 2026 revision."""
import os
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "figs"))   # repository figs/ folder


def apply_style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "savefig.dpi": 200,
        "mathtext.fontset": "cm",
    })
