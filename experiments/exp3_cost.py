"""
Experiment 3: accuracy per unit of work (SP 18 "computational comparisons").

SP 18 slide 44: "The main computation effort ... is the repeated
evaluation of f."  RK4 costs 4 evaluations per step; Euler and Velocity
Verlet cost 1 (Verlet reuses a(t + dt) on the next step).  So comparing
methods at the same h is not a fair fight.  Two fair comparisons:

  (A) Short term: error after one Mercury orbit vs total f-evaluations,
      from Experiment 2's data (exact Kepler solution).
  (B) Long term: relative energy error over 1000 years with EQUAL cost,
      4 f-evaluations per simulated day for every method:
          RK4 with h = 1 day,  Euler and Verlet with h = 0.25 day.

Usage:
    python experiments/exp3_cost.py          # run (B) + plot
    python experiments/exp3_cost.py --plot   # re-plot saved results
Requires results/exp2_convergence.npz (run exp2_convergence.py first).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from plotstyle import COLORS, LABELS, METHODS, RESULTS_DIR, TEXT_2, plt, save
from exp1_energy_drift import window_max
from exp2_convergence import T as T_ORBIT
from nbody.constants import DAYS_PER_YEAR
from nbody.horizons import load_state
from nbody.integrators import EVALS_PER_STEP, integrate
from nbody.physics import pack, unpack, total_energy

T_END = 1000.0
EVALS_PER_DAY = 4
H = {m: EVALS_PER_STEP[m] / EVALS_PER_DAY / DAYS_PER_YEAR for m in METHODS}
OUT = os.path.join(RESULTS_DIR, "exp3_cost.npz")
EXP2 = os.path.join(RESULTS_DIR, "exp2_convergence.npz")


def run():
    r0, v0 = load_state("horizons_t0.csv")
    alpha, E0 = pack(r0, v0), total_energy(r0, v0)
    out = {}
    for m in METHODS:
        t0 = time.time()
        save_every = int(round(10 / (H[m] * DAYS_PER_YEAR)))     # every 10 days
        t, W = integrate(m, alpha, 0.0, T_END, H[m], save_every=save_every)
        E = np.array([total_energy(*unpack(w)) for w in W])
        out[f"t_{m}"], out[f"rel_{m}"] = t, np.abs(E - E0) / abs(E0)
        print(f"{m:7s} h = {H[m] * DAYS_PER_YEAR:.2f} d  {time.time() - t0:5.1f}s  "
              f"max E_Rel = {out[f'rel_{m}'].max():.2e}, at 1000 yr = {out[f'rel_{m}'][-1]:.2e}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(OUT, **out)


def plot():
    d2, d3 = np.load(EXP2), np.load(OUT)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 6))

    # ---- (A) error vs work, one orbit -----------------------------------
    for m in METHODS:
        h, err = d2[f"h_{m}"], d2[f"err_{m}"]
        N = np.round(T_ORBIT / h)                      # steps per orbit
        evals = N * EVALS_PER_STEP[m] + (1 if m == "verlet" else 0)
        axA.loglog(evals, err, "o-", color=COLORS[m], ms=8, mec="white",
                   mew=1.5, label=LABELS[m])
        # RK4's last point is near the axis, so its label goes beside it
        beside = m == "rk4"
        axA.annotate(LABELS[m], (evals[-1], err[-1]),
                     xytext=(10, 0) if beside else (0, -14),
                     textcoords="offset points", ha="left" if beside else "center",
                     va="center" if beside else "baseline", color=TEXT_2,
                     fontsize=11)
    axA.set_xlabel("Total evaluations of f for one orbit (cost)")
    axA.set_ylabel("Position error after one orbit (AU)")
    axA.set_title("A. Short term: for the same work,\nRK4 is far more accurate")
    axA.legend(loc="lower left")

    # ---- (B) energy error at equal cost, 1000 years ----------------------
    label_dy = {"euler": 0, "rk4": 0, "verlet": 0}
    for m in METHODS:
        t, rel = d3[f"t_{m}"][1:], d3[f"rel_{m}"][1:]
        tw, yw = window_max(t, rel)
        axB.loglog(tw, yw, color=COLORS[m], label=LABELS[m])
        axB.annotate(LABELS[m], (tw[-1], yw[-1]), xytext=(8, label_dy[m]),
                     textcoords="offset points", va="center", color=TEXT_2,
                     fontsize=11)
    # crossover: RK4 exceeds Verlet's largest error of the whole run
    t_rk, rk = d3["t_rk4"], d3["rel_rk4"]
    t_cross = t_rk[np.argmax(rk > d3["rel_verlet"].max())]
    axB.axvline(t_cross, color="#999999", lw=1, ls="--")
    axB.annotate(f"RK4 passes Verlet\nat ~{t_cross:.0f} years", (t_cross, 1e-3),
                 xytext=(-8, 0), textcoords="offset points", ha="right",
                 va="center", color=TEXT_2, fontsize=11)

    axB.set_xlabel("Simulated time (years)")
    axB.set_ylabel(r"Relative energy error  $|E(t)-E(0)|\,/\,|E(0)|$")
    axB.set_title("B. Long term, equal work: Verlet (h = 6 h) beats\n"
                  f"RK4 (h = 1 day) on energy after ~{t_cross:.0f} years")
    axB.set_xlim(right=T_END * 8)

    fig.text(0.0, -0.04, "A: Sun + Mercury orbit vs exact Kepler solution (Experiment 2 data).   "
             "B: Sun + 8 planets, 1000 years; lines show the largest error within "
             "log-spaced time windows.", fontsize=10, color=TEXT_2)
    fig.tight_layout()
    save(fig, "fig3_cost")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
