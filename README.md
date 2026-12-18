# Numerical Integrators for the Solar System N-Body Problem

CSc 30100 Scientific Programming, Fall 2026, Final Project

**Question:** How do numerical integrators compare in accuracy, stability, and
long-term energy conservation when simulating the solar system?

## Model

Sun plus 8 planets, treated as point masses under Newton's second law and the
universal law of gravitation. The state is 9 bodies × (position, velocity) × 3 =
54 first-order ODEs, `y' = f(t, y)`.

- Units: AU, Julian years, solar masses. G = 4π² is the textbook value; the
  code uses the IAU value, which is 4π²(1 − 3.8×10⁻⁵).
- Initial conditions: JPL Horizons state vectors at 2025-01-01 00:00 TDB.
  These are solar-system-barycentric, in the ecliptic J2000 frame. Each planet
  is its system barycenter, carrying planet + moons mass from DE440.
- Validation: a SciPy DOP853 reference run (rtol 1e-13) matches JPL after one
  year to 31 km for Earth and 88 km for Mercury.

## Course methods used

| Course topic | Where | What |
|---|---|---|
| SP 18 IVPs | `nbody/integrators.py` | Euler τ=O(h), RK4 τ=O(h⁴), Velocity Verlet O(Δt²) |
| SP 07 Errors | experiments | absolute/relative error of energy and positions; truncation vs. modeling error |
| SP 08 Sums | `nbody/summation.py` | recursive, pairwise, compensated summation; compensated state update |
| SP 13 Roots | `nbody/kepler.py` | Newton's method for Kepler's equation `E − e sin E = M` |
| SP 24 Approximation | `nbody/fitting.py` | least squares on ln(err) vs ln(h) (power law `y = b xᵃ`) → order of convergence |

## Layout

```
nbody/            library code
  constants.py    units, G, masses (DE440), Horizons IDs
  horizons.py     download / load JPL Horizons vectors
  physics.py      accelerations, f(t, y), total energy
  integrators.py  Euler, RK4, Velocity Verlet, integrate()
  summation.py    SP 08 summation algorithms
  kepler.py       Newton's method + analytic 2-body orbit
  fitting.py      SP 24 least squares, power-law fit
experiments/      one script per result / figure
data/             saved Horizons CSVs (reproducible offline)
figures/          output charts
```

## Figures

Each script writes `results/*.npz` and `figures/*.png`; add `--plot` to
re-draw from saved results without re-running.

| Figure | Script | Finding |
|---|---|---|
| 1 | `exp1_energy_drift.py` | Same h = 1 day: RK4's energy error grows ∝ t; Verlet's stays bounded; crossover ~304 yr |
| 2 | `exp2_convergence.py` | Measured orders: Euler 0.99, Verlet 2.00, RK4 4.08 (least squares on ln err vs ln h) |
| 3 | `exp3_cost.py` | Equal work: RK4 wins short-term accuracy; Verlet wins energy after ~19 yr |
| 4 | `exp4_vs_jpl.py` | vs JPL after 1 yr: RK4 reaches the model limit from Earth outward; G = 4π² costs Earth 74,000 km |
| 5 | `exp5_summation.py` | Round-off stalls ordinary updates at ~1e-14 AU; compensated summation reaches ~1e-16 AU |
| 6 | `exp6_orbit_map.py` | Map of where each method puts Mercury to Mars after 1 yr vs JPL (no saved results; always re-runs) |

Run order: 2 before 3 and 5 (they reuse its results).

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python experiments/fetch_horizons.py   # already done; data/ is saved
```
