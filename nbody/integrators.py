"""
One-step methods for the IVP  dy/dt = f(t, y),  a <= t <= b,  y(a) = alpha
(SP 18 "Initial Value Problems", after Burden & Faires, Ch. 5).

Notation follows the slides:
    h      step size,  t_i = a + i*h,  i = 0, 1, ..., N
    w_i    approximation to y(t_i),  w_0 = alpha
    tau    local truncation error

    Method              tau          f-evaluations per step
    Euler               O(h)         1
    Runge-Kutta 4       O(h^4)       4
    Velocity Verlet     O(h^2)*      1  (the new a(t+dt) is reused next step)

  * SP 18 slide 106: Verlet x has local error O(dt^4), global O(dt^2).

Each *_step function advances one step.  integrate() runs the loop and
records the state every `save_every` steps so long runs fit in memory.
"""

import numpy as np

from .constants import MASSES
from .physics import f, accelerations, pack, unpack
from .summation import CompensatedAccumulator


# ---------------------------------------------------------------- Euler
def euler_step(t, w, h, m):
    """Euler's method:  w_{i+1} = w_i + h f(t_i, w_i)."""
    return h * f(t, w, m)


# ---------------------------------------------------------------- RK4
def rk4_step(t, w, h, m):
    """
    Runge-Kutta method of order four (SP 18 slide 43):
        k1 = h f(t_i,       w_i)
        k2 = h f(t_i + h/2, w_i + k1/2)
        k3 = h f(t_i + h/2, w_i + k2/2)
        k4 = h f(t_{i+1},   w_i + k3)
        w_{i+1} = w_i + (k1 + 2 k2 + 2 k3 + k4) / 6
    Applied to the whole state vector at once, which is the
    "generalized RK4 for systems" of slides 87-89.
    """
    k1 = h * f(t, w, m)
    k2 = h * f(t + h / 2, w + k1 / 2, m)
    k3 = h * f(t + h / 2, w + k2 / 2, m)
    k4 = h * f(t + h, w + k3, m)
    return (k1 + 2 * k2 + 2 * k3 + k4) / 6


# ---------------------------------------------------------------- Verlet
def verlet_step(t, w, h, m, a_t=None):
    """
    Velocity Verlet (SP 18 slide 104), with dt = h:
        1) v(t + dt/2) = v(t) + a(t) dt/2
        2) x(t + dt)   = x(t) + v(t + dt/2) dt
        3) v(t + dt)   = v(t + dt/2) + a(t + dt) dt/2
    a(t + dt) is computed from the new positions x(t + dt).

    Returns (increment, a(t + dt)) so the caller can reuse the
    acceleration on the next step: one force evaluation per step.
    """
    x, v = unpack(w)
    if a_t is None:
        a_t = accelerations(x, m)
    v_half = v + a_t * h / 2                       # step 1
    dx = v_half * h                                # step 2: x(t+dt) = x + dx
    a_new = accelerations(x + dx, m)
    dv = (a_t + a_new) * h / 2                     # steps 1+3: v(t+dt) = v + dv
    # Return the increments themselves (not new - old) so that the
    # compensated update in integrate() sees the unrounded increments.
    return pack(dx, dv), a_new


STEPS = {"euler": euler_step, "rk4": rk4_step, "verlet": verlet_step}
EVALS_PER_STEP = {"euler": 1, "rk4": 4, "verlet": 1}


def integrate(method, alpha, a, b, h, m=MASSES, save_every=1, compensated=False):
    """
    Solve y' = f(t, y), y(a) = alpha on [a, b] with fixed step h.

    method      : "euler", "rk4" or "verlet"
    m           : body masses (default: Sun + 8 planets)
    compensated : if True, accumulate w_{i+1} = w_i + increment with
                  compensated (Kahan) summation, SP 08 slide 34.

    Returns (t, W) with W[k] the state at t[k] (every save_every steps,
    always including t = a and t = b).
    """
    N = int(round((b - a) / h))
    h = (b - a) / N              # adjust h slightly so that t_N = b exactly
    step = STEPS[method]

    w = np.array(alpha, dtype=float)
    acc = CompensatedAccumulator(w) if compensated else None
    a_t = None                                     # cached a(t) for Verlet

    ts, W = [a], [w.copy()]
    for i in range(N):
        t = a + i * h
        if method == "verlet":
            dw, a_t = step(t, w, h, m, a_t)
        else:
            dw = step(t, w, h, m)

        if compensated:
            w = acc.add(dw).copy()
        else:
            w = w + dw

        if (i + 1) % save_every == 0 or i == N - 1:
            ts.append(a + (i + 1) * h)
            W.append(w.copy())
    return np.array(ts), np.array(W)
