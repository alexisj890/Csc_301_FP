"""
Experiment 6: where each method puts the planets vs where they really were.

Same runs as Experiment 4 (JPL start 2025-01-01, one Julian year, h = 1 day),
drawn as a top-down map (ecliptic x-y plane, solar-system barycenter frame).

  fig6a: Mercury to Mars, with a dashed line from NASA's position to Euler's.
  fig6b: zoom on Mercury, the planet where Verlet and RK4 differ the most.

Gray orbits are the high-accuracy SciPy reference run (for context only).
Distances printed and labeled are full 3-D errors, the same as Experiment 4.

Usage:  python experiments/exp6_orbit_map.py      (takes a few seconds)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from scipy.integrate import solve_ivp

from plotstyle import COLORS, LABELS, METHODS, TEXT, TEXT_2, plt, save
from nbody.constants import DAYS_PER_YEAR, NAMES
from nbody.horizons import load_state
from nbody.integrators import integrate
from nbody.physics import f, pack, unpack

AU_KM = 149597870.7
INNER = [1, 2, 3, 4]                         # Mercury, Venus, Earth, Mars


def main():
    r0, v0 = load_state("horizons_t0.csv")
    r_jpl, _ = load_state("horizons_t1.csv")
    alpha = pack(r0, v0)

    final, err = {}, {}
    for m in METHODS:
        _, W = integrate(m, alpha, 0.0, 1.0, 1.0 / DAYS_PER_YEAR, save_every=10**9)
        final[m] = unpack(W[-1])[0]
        err[m] = np.linalg.norm(final[m] - r_jpl, axis=1) * AU_KM
        print(f"{m:7s}" + "".join(f"  {NAMES[i]} {err[m][i]:.3g} km" for i in INNER))

    # one orbit per planet, centered on t = 1 year (the comparison time)
    ref = solve_ivp(f, (0.0, 1.95), alpha, method="DOP853", rtol=1e-12, atol=1e-14,
                    t_eval=np.linspace(0, 1.95, 4000))
    path = ref.y.T[:, :27].reshape(-1, 9, 3)
    period = {1: 0.241, 2: 0.615, 3: 1.0, 4: 1.881}          # years

    fig, ax = plt.subplots(figsize=(10, 7))          # map of Mercury to Mars
    figz, az = plt.subplots(figsize=(10, 7))         # zoom on Mercury
    for a in (ax, az):
        for i in INNER:
            k = np.abs(ref.t - 1.0) <= period[i] / 2
            a.plot(path[k, i, 0], path[k, i, 1], color="#cfcfcf", lw=1.5, zorder=1)
        a.set_aspect("equal")
        a.set_xlabel("x (AU)")
        a.set_ylabel("y (AU)")

    # ---- fig6a: inner solar system
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.9, 1.9)
    white = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
    side = {1: "right", 2: "right", 3: "left", 4: "right"}    # label side of Euler's dot
    ax.plot(*r_jpl[0, :2], "o", color="#f2a600", ms=14, zorder=2)
    ax.annotate("Sun", r_jpl[0, :2], xytext=(10, -14), textcoords="offset points",
                color=TEXT_2, fontsize=11)
    for i in INNER:
        ax.plot([r_jpl[i, 0], final["euler"][i, 0]], [r_jpl[i, 1], final["euler"][i, 1]],
                ls="--", lw=1.2, color=COLORS["euler"], zorder=2)
        ax.annotate(NAMES[i], r_jpl[i, :2], xytext=(12, 8), textcoords="offset points",
                    color=TEXT, fontsize=12, fontweight="bold", bbox=white, zorder=3)
        ax.annotate(f"{NAMES[i]} (Euler)\n{err['euler'][i] / 1e6:.0f} million km off",
                    final["euler"][i, :2], xytext=(-11 if side[i] == "right" else 11, 0),
                    textcoords="offset points", ha=side[i], va="center",
                    color=TEXT, fontsize=10, bbox=white, zorder=3)
    ax.set_title("After one year: Euler's planets are\nin the wrong place")

    # ---- fig6b: zoom on Mercury
    c, half = r_jpl[1, :2], 0.03
    az.set_xlim(c[0] - half, c[0] + half)
    az.set_ylim(c[1] - half, c[1] + half)
    az.annotate(f"Velocity Verlet\n{err['verlet'][1] / 1e6:.1f} million km off",
                final["verlet"][1, :2], xytext=(14, 16), textcoords="offset points",
                color=TEXT, fontsize=11, va="center")
    az.annotate(f"NASA and Runge-Kutta 4\n(RK4 is {err['rk4'][1]:,.0f} km off)", c,
                xytext=(18, 16), textcoords="offset points", color=TEXT,
                fontsize=11, va="center")
    az.set_title("Zoom on Mercury: Verlet is slightly off,\nRK4 lands on NASA's position")

    for a in (ax, az):
        size = 1.0 if a is ax else 1.5
        for m, ms in (("euler", 9), ("verlet", 9), ("rk4", 5)):
            a.plot(final[m][INNER, 0], final[m][INNER, 1], "o", color=COLORS[m],
                   ms=ms * size, label=LABELS[m], zorder=4)
        a.plot(r_jpl[INNER, 0], r_jpl[INNER, 1], "o", mfc="none", mec=TEXT, mew=1.8,
               ms=15 * size, label="NASA JPL (actual)", zorder=5)

    # Legends with equal-size dots (map markers differ in size only so that
    # overlapping dots stay visible).  Euler is outside the Mercury zoom.
    def legend(a, methods):
        hs = [plt.Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=TEXT,
                         mew=1.8, label="NASA JPL (actual)")]
        hs += [plt.Line2D([], [], ls="", marker="o", ms=10, color=COLORS[m],
                          label=LABELS[m]) for m in methods]
        a.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                 borderaxespad=0, labelspacing=0.8)

    legend(ax, METHODS)
    legend(az, ["rk4", "verlet"])
    for a in (ax, az):
        a.text(0, -0.13, "Top view, h = 1 day, start 2025-01-01. Gray: reference orbit. "
               "Dots not to scale.", transform=a.transAxes, fontsize=10, color=TEXT_2)
    save(fig, "fig6a_orbit_map")
    save(figz, "fig6b_mercury_zoom")


if __name__ == "__main__":
    main()
