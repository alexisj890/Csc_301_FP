"""
Experiment 2: order of convergence (SP 18 + SP 13 + SP 24).

Test problem: the Sun and one planet on Mercury's orbit
(a = 0.387 AU, e = 0.2056), integrated for one full orbital period T.
Unlike the 9-body problem this has an exact solution: Kepler's equation
M = E - e sin E, solved by Newton's method (SP 13), gives the true
position y(T).  The global error at the end of the run is

    err(h) = | w_N - y(T) |        (AU, planet relative to the Sun)

Theory says err ~ b h^p with p = 1 (Euler), 2 (Verlet), 4 (RK4).
We measure p as the slope of a least-squares line through
(ln h, ln err), SP 24 slides 12 and 30.

Usage:
    python experiments/exp2_convergence.py          # run + plot
    python experiments/exp2_convergence.py --plot   # re-plot saved results
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from plotstyle import COLORS, LABELS, METHODS, RESULTS_DIR, TEXT_2, plt, save
from nbody.constants import G, MASSES, DAYS_PER_YEAR
from nbody.fitting import power_law_fit
from nbody.integrators import integrate
from nbody.kepler import kepler_position, periapsis_state
from nbody.physics import pack, unpack

A_AXIS, ECC = 0.387, 0.2056                 # Mercury's orbit
M2 = np.array([MASSES[0], MASSES[1]])       # Sun, Mercury
MU = G * M2.sum()
T = 2 * np.pi * np.sqrt(A_AXIS**3 / MU)     # one orbital period (years)

# Steps per orbit, doubling (h halves each time).  Ranges are chosen so each
# method stays well above round-off error and inside its asymptotic regime.
STEPS = {
    "euler":  [2000, 4000, 8000, 16000, 32000, 64000],
    "verlet": [100, 200, 400, 800, 1600, 3200],
    # RK4: coarser steps are pre-asymptotic (local order 4.3), and past 3200
    # round-off appears (error ~1e-13 AU, local order drops to 3.9).
    "rk4":    [200, 400, 800, 1600, 3200],
}
OUT = os.path.join(RESULTS_DIR, "exp2_convergence.npz")


def initial_state():
    """Sun and planet at periapsis, in the center-of-mass frame."""
    rp, vp = periapsis_state(A_AXIS, ECC, MU)
    f_sun, f_pl = M2[1] / M2.sum(), M2[0] / M2.sum()
    r = np.array([-f_sun * rp, f_pl * rp])
    v = np.array([-f_sun * vp, f_pl * vp])
    return pack(r, v)


def run():
    alpha = initial_state()
    exact = kepler_position(T, A_AXIS, ECC, MU)      # Newton's method inside
    out = {}
    for m in METHODS:
        hs, errs = [], []
        for N in STEPS[m]:
            h = T / N
            _, W = integrate(m, alpha, 0.0, T, h, m=M2, save_every=N)
            r, _ = unpack(W[-1])
            rel = r[1] - r[0]                         # planet relative to Sun
            hs.append(h)
            errs.append(np.linalg.norm(rel[:2] - exact))
        p, b = power_law_fit(hs, errs)
        out[f"h_{m}"], out[f"err_{m}"] = np.array(hs), np.array(errs)
        out[f"p_{m}"], out[f"b_{m}"] = p, b
        # local order between successive halvings of h: log2(err(h) / err(h/2))
        local = [np.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
        print(f"{m:7s} fitted order p = {p:.3f}")
        print("        errors (AU): " + ", ".join(f"{e:.2e}" for e in errs))
        print("        local orders: " + ", ".join(f"{q:.2f}" for q in local))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(OUT, **out)


def plot():
    d = np.load(OUT)
    expected = {"euler": 1, "verlet": 2, "rk4": 4}
    fig, ax = plt.subplots()
    for m in METHODS:
        h_days = d[f"h_{m}"] * DAYS_PER_YEAR
        err = d[f"err_{m}"]
        p, b = float(d[f"p_{m}"]), float(d[f"b_{m}"])
        ax.loglog(h_days, err, "o", color=COLORS[m], ms=8, label=LABELS[m],
                  mec="white", mew=1.5, zorder=3)
        # least-squares fit line  err = b h^p  (fit was done with h in years)
        hh = np.array([h_days.min(), h_days.max()])
        ax.loglog(hh, b * (hh / DAYS_PER_YEAR) ** p, "-", color=COLORS[m],
                  lw=2, zorder=2)
        ax.annotate(f"{LABELS[m]}\nslope p = {p:.2f}  (theory {expected[m]})",
                    (h_days.max(), err.max()), xytext=(10, 0),
                    textcoords="offset points", va="center",
                    color=TEXT_2, fontsize=11)

    ax.set_xlabel("Step size h (days)")
    ax.set_ylabel("Position error after one orbit (AU)")
    ax.set_title("Measured order of convergence matches theory:\n"
                 "halving h cuts error 2× (Euler), 4× (Verlet), 16× (RK4)")
    ax.text(0, -0.2, "Sun + Mercury orbit (e = 0.2056), one period (88 days); exact answer "
            "from Kepler's equation via Newton's method.\n"
            "Lines: least-squares fit of ln(error) vs ln(h).",
            transform=ax.transAxes, fontsize=10, color=TEXT_2, va="top")
    ax.set_xlim(right=5)                              # room for labels
    ax.legend(loc="lower right")
    save(fig, "fig2_convergence")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
