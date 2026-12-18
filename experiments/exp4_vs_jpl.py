"""
Experiment 4: simulated positions after one year vs NASA JPL Horizons (SP 07).

Start from the JPL state at 2025-01-01, integrate 1 Julian year with
h = 1 day, and compare each planet's position with JPL's at 2026-01-01 06:00:

    E_Abs = | r_sim - r_JPL |      (reported in km)

Two neutral references separate the kinds of error (SP 07):
  * SciPy DOP853 at rtol 1e-13: essentially no truncation error, so what is
    left is MODEL error (no moons, asteroids, relativity, ...).
  * RK4 with G = 4 pi^2 instead of the IAU value: the error from a
    rounded physical constant.  Only G*m enters the equations, so this is
    done by scaling every mass by 4 pi^2 / G_IAU.

Usage:
    python experiments/exp4_vs_jpl.py          # run + plot
    python experiments/exp4_vs_jpl.py --plot   # re-plot saved results
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.integrate import solve_ivp

from plotstyle import COLORS, LABELS, METHODS, RESULTS_DIR, TEXT_2, plt, save
from nbody.constants import DAYS_PER_YEAR, G, G_KEPLER, MASSES, NAMES
from nbody.horizons import load_state
from nbody.integrators import integrate
from nbody.physics import f, pack, unpack

AU_KM = 149597870.7
H = 1.0 / DAYS_PER_YEAR
OUT = os.path.join(RESULTS_DIR, "exp4_vs_jpl.npz")
REF_GRAY = "#8c8c8c"


def run():
    r0, v0 = load_state("horizons_t0.csv")
    r_jpl, _ = load_state("horizons_t1.csv")
    alpha = pack(r0, v0)

    def err_km(w):
        r, _ = unpack(w)
        return np.linalg.norm(r - r_jpl, axis=1)[1:] * AU_KM   # planets only

    out = {}
    for m in METHODS:
        _, W = integrate(m, alpha, 0.0, 1.0, H, save_every=10**9)
        out[m] = err_km(W[-1])

    # reference: SciPy high-accuracy solution (check only, not our method)
    ref = solve_ivp(f, (0.0, 1.0), alpha, method="DOP853", rtol=1e-13, atol=1e-15)
    out["scipy"] = err_km(ref.y[:, -1])

    # RK4 with the textbook constant G = 4 pi^2
    _, W = integrate("rk4", alpha, 0.0, 1.0, H, m=MASSES * G_KEPLER / G, save_every=10**9)
    out["rk4_4pi2"] = err_km(W[-1])

    print(f"{'planet':8s}" + "".join(f"{k:>12s}" for k in out))
    for i, name in enumerate(NAMES[1:]):
        print(f"{name:8s}" + "".join(f"{out[k][i]:12.3g}" for k in out))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(OUT, **out)


def plot():
    d = np.load(OUT)
    planets = NAMES[1:]
    x = np.arange(len(planets))
    fig, ax = plt.subplots(figsize=(11, 6))

    # neutral references first (drawn underneath)
    ax.scatter(x, d["scipy"], marker="_", s=500, lw=2.5, color=REF_GRAY,
               label="Model limit (SciPy, ~no truncation error)", zorder=2)
    ax.scatter(x, d["rk4_4pi2"], marker="D", s=50, facecolor="white",
               edgecolor=REF_GRAY, lw=1.5, label=r"RK4 with $G = 4\pi^2$", zorder=2)

    offsets = {"euler": -0.18, "rk4": 0.0, "verlet": 0.18}
    for m in METHODS:
        ax.scatter(x + offsets[m], d[m], s=70, color=COLORS[m], edgecolor="white",
                   lw=1.5, label=LABELS[m], zorder=3)

    ax.set_yscale("log")
    ax.set_xticks(x, planets)
    ax.set_ylabel("Position error after 1 year vs JPL (km)")
    ax.set_title("After one year (h = 1 day): from Earth outward RK4 reaches the model's\n"
                 r"own limit, while using $G = 4\pi^2$ costs Earth 74,000 km")
    ax.text(0, -0.14, "Start: JPL Horizons state 2025-01-01. Compare: JPL position one "
            "Julian year later. Earth = Earth-Moon barycenter; outer planets = system barycenters.",
            transform=ax.transAxes, fontsize=10, color=TEXT_2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_vs_jpl")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
