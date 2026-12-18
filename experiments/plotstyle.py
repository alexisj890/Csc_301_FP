"""
Shared chart style for every figure, so slides and report look consistent.

Colors: the first three slots of a colorblind-validated categorical palette
(blue, orange, aqua).  Each method always keeps the same color in every
figure.  Lines are also labeled directly, so color is never the only cue.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "figures")
RESULTS_DIR = os.path.join(ROOT, "results")

COLORS = {"euler": "#257de0", "rk4": "#f47230", "verlet": "#00b894"}
LABELS = {"euler": "Euler", "rk4": "Runge-Kutta 4", "verlet": "Velocity Verlet"}
METHODS = ["euler", "rk4", "verlet"]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.figsize": (10, 5.6),          # 16:9-ish, fits a slide
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": "#bbbbbb",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "lines.linewidth": 2.0,
    "legend.frameon": False,
    "text.color": TEXT,
})


def save(fig, name):
    """Save a figure as PNG (used in both slides and report)."""
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight")
    print("saved figures/" + name + ".png")
