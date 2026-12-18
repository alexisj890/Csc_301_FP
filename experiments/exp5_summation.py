"""
Experiment 5: round-off in the time-stepping sum (SP 08 + SP 07).

Every step performs  w_{i+1} = w_i + (increment), i.e. the final state is
a SUM of N terms: alpha + increment_1 + ... + increment_N.  The increments
are tiny compared to w, so each floating-point addition loses low-order
bits of the increment (SP 08: recursive summation, error bound grows with n).

Total error = truncation error (falls like h^4 for RK4)
            + round-off error   (grows with the number of steps N = T/h).

We repeat Experiment 2's exact test (Sun + Mercury orbit vs Kepler/Newton)
with RK4 down to very small h, updating the state either
  * recursively:  w = w + increment                    (ordinary)
  * compensated:  SP 08 slide 34 algorithm, element-wise on w

Usage:
    python experiments/exp5_summation.py          # run + plot
    python experiments/exp5_summation.py --plot   # re-plot saved results
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from plotstyle import COLORS, RESULTS_DIR, TEXT_2, plt, save
from exp2_convergence import A_AXIS, ECC, M2, MU, T, initial_state
from nbody.constants import DAYS_PER_YEAR
from nbody.integrators import integrate
from nbody.kepler import kepler_position
from nbody.physics import unpack

STEPS = [800, 1600, 3200, 6400, 12800, 25600, 51200, 102400, 204800, 409600]
OUT = os.path.join(RESULTS_DIR, "exp5_summation.npz")
EXP2 = os.path.join(RESULTS_DIR, "exp2_convergence.npz")

# second color for the compensated variant: slot 1 (blue); RK4 keeps orange
C_RECURSIVE = COLORS["rk4"]
C_COMPENSATED = COLORS["euler"]


def run():
    alpha = initial_state()
    exact = kepler_position(T, A_AXIS, ECC, MU)
    errs = {False: [], True: []}
    for N in STEPS:
        t0 = time.time()
        for comp in (False, True):
            _, W = integrate("rk4", alpha, 0.0, T, T / N, m=M2,
                             save_every=N, compensated=comp)
            r, _ = unpack(W[-1])
            errs[comp].append(np.linalg.norm((r[1] - r[0])[:2] - exact))
        print(f"N = {N:7d}   recursive {errs[False][-1]:.2e}   "
              f"compensated {errs[True][-1]:.2e}   ({time.time() - t0:.1f}s)")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(OUT, N=np.array(STEPS), h=T / np.array(STEPS),
             recursive=np.array(errs[False]), compensated=np.array(errs[True]))


def plot():
    d = np.load(OUT)
    d2 = np.load(EXP2)
    h_days = d["h"] * DAYS_PER_YEAR
    fig, ax = plt.subplots()

    # truncation-only prediction: Experiment 2's least-squares fit err = b h^p
    p, b = float(d2["p_rk4"]), float(d2["b_rk4"])
    ax.loglog(h_days, b * d["h"] ** p, ls="--", lw=1.5, color="#999999",
              label=f"Truncation only (fit from Fig. 2, slope {p:.2f})", zorder=1)

    ax.loglog(h_days, d["recursive"], "o-", color=C_RECURSIVE, ms=8,
              mec="white", mew=1.5, label="Recursive update  w = w + Δw", zorder=3)
    ax.loglog(h_days, d["compensated"], "o-", color=C_COMPENSATED, ms=8,
              mec="white", mew=1.5, label="Compensated update", zorder=3)

    i_min = int(np.argmin(d["recursive"]))
    ax.annotate(f"best recursive: {d['recursive'][i_min]:.0e} AU\n"
                "then round-off grows with more steps",
                (h_days[i_min], d["recursive"][i_min]), xytext=(0, 75),
                textcoords="offset points", ha="center", color=TEXT_2, fontsize=11)
    ax.annotate("floor ≈ 1e-16 AU: limit of double\nprecision at Mercury's distance",
                (h_days[-1], d["compensated"][-1]), xytext=(0, 12),
                textcoords="offset points", ha="right", va="bottom", color=TEXT_2, fontsize=11)

    ax.set_ylim(1e-18, 3e-9)               # truncation line continues below; clip
    ax.invert_xaxis()                      # smaller steps to the right
    ax.set_xlabel("Step size h (days)   →  smaller steps, more additions")
    ax.set_ylabel("Position error after one orbit (AU)")
    ax.set_title("Round-off stalls the ordinary update near 1e-14 AU;\n"
                 "compensated summation gets about 100× further")
    ax.text(0, -0.18, "RK4, Sun + Mercury orbit, one period, vs exact Kepler/Newton solution. "
            "Double precision: machine epsilon ≈ 2.2e-16.",
            transform=ax.transAxes, fontsize=10, color=TEXT_2)
    ax.legend(loc="upper right")
    save(fig, "fig5_summation")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
