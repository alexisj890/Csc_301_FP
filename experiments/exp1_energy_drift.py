"""
Experiment 1: long-term energy conservation (SP 18 + SP 07).

Integrate the Sun + 8 planets for 1000 years with the SAME step size
h = 1 day for Euler, RK4 and Velocity Verlet, and track the relative
energy error

    E_Rel(t) = |E(t) - E(0)| / |E(0)|          (SP 07 slide 4)

The exact solution conserves E, so any nonzero E_Rel is numerical error.

Usage:
    python experiments/exp1_energy_drift.py          # run + plot
    python experiments/exp1_energy_drift.py --plot   # re-plot saved results
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from plotstyle import COLORS, LABELS, METHODS, RESULTS_DIR, TEXT_2, plt, save
from nbody.constants import DAYS_PER_YEAR
from nbody.horizons import load_state
from nbody.integrators import integrate
from nbody.physics import pack, unpack, total_energy

T_END = 1000.0               # years
H = 1.0 / DAYS_PER_YEAR      # 1 day
SAVE_EVERY = 10              # record every 10 days
OUT = os.path.join(RESULTS_DIR, "exp1_energy_drift.npz")


def run():
    r0, v0 = load_state("horizons_t0.csv")
    alpha = pack(r0, v0)
    E0 = total_energy(r0, v0)
    out = {}
    for m in METHODS:
        t0 = time.time()
        t, W = integrate(m, alpha, 0.0, T_END, H, save_every=SAVE_EVERY)
        E = np.array([total_energy(*unpack(w)) for w in W])
        out[f"t_{m}"] = t
        out[f"rel_{m}"] = np.abs(E - E0) / abs(E0)
        print(f"{m:7s} {time.time() - t0:5.1f}s   E_Rel at {T_END:.0f} yr = {out[f'rel_{m}'][-1]:.2e}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(OUT, **out)


def window_max(t, y, n_bins=60):
    """
    Largest value of y inside log-spaced time windows.

    Verlet's energy error oscillates every orbit (thousands of times), which
    would plot as a solid band.  Plotting the maximum per window shows the
    envelope - the worst error reached so far in that stretch of time - and is
    applied identically to every method.
    """
    edges = np.logspace(np.log10(t[0]), np.log10(t[-1]), n_bins + 1)
    # clip so the final time (t == last edge) joins the last window instead of
    # forming a one-point window of its own
    idx = np.clip(np.digitize(t, edges), 1, n_bins)
    tc, ym = [], []
    for k in range(1, n_bins + 1):
        sel = idx == k
        if sel.any():
            tc.append(t[sel][np.argmax(y[sel])])
            ym.append(y[sel].max())
    return np.array(tc), np.array(ym)


def plot():
    d = np.load(OUT)
    fig, ax = plt.subplots()
    label_dy = {"euler": 0, "rk4": 8, "verlet": -8}       # keep end labels apart
    for m in METHODS:
        t, rel = d[f"t_{m}"][1:], d[f"rel_{m}"][1:]       # skip t = 0 (log axis)
        tw, yw = window_max(t, rel)
        ax.loglog(tw, yw, color=COLORS[m], label=LABELS[m])
        ax.annotate(LABELS[m], (tw[-1], yw[-1]), xytext=(8, label_dy[m]),
                    textcoords="offset points", va="center",
                    color=TEXT_2, fontsize=12)

    # crossover: first time RK4 exceeds Verlet's largest error of the whole run
    t_rk, rk = d["t_rk4"], d["rel_rk4"]
    v_max = d["rel_verlet"].max()
    t_cross = t_rk[np.argmax(rk > v_max)]
    ax.axvline(t_cross, color="#999999", lw=1, ls="--")
    ax.annotate(f"RK4 passes Verlet\nat ~{t_cross:.0f} years", (t_cross, 1e-3),
                xytext=(-8, 0), textcoords="offset points", ha="right",
                va="center", color=TEXT_2, fontsize=11)

    ax.set_xlabel("Simulated time (years)")
    ax.set_ylabel(r"Relative energy error  $|E(t)-E(0)|\,/\,|E(0)|$")
    ax.set_title("Same step (h = 1 day): RK4 starts more accurate but drifts;\n"
                 "Verlet's error stays bounded and wins long-term")
    ax.text(0, -0.16, "Each line: largest error within log-spaced time windows. "
            "Sun + 8 planets, JPL initial conditions 2025-01-01.",
            transform=ax.transAxes, fontsize=10, color=TEXT_2)
    ax.set_xlim(right=T_END * 8)             # room for the direct labels
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.72))
    save(fig, "fig1_energy_drift")


if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run()
    plot()
