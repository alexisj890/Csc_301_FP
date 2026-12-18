"""
Analytic two-body orbit via Kepler's equation, solved with Newton's method
(SP 13 "Roots of Equations of a Single Variable", after Burden & Faires, Ch. 2).

For a body on an elliptical orbit (semi-major axis a, eccentricity e)
the mean anomaly M grows linearly in time,  M = M_0 + n t,  n = sqrt(mu/a^3),
and the eccentric anomaly E solves Kepler's equation

    f(E) = E - e sin E - M = 0,      f'(E) = 1 - e cos E.

There is no closed form for E, so we find the root with Newton's method:

    p_n = p_{n-1} - f(p_{n-1}) / f'(p_{n-1}),   n >= 1.

This exact solution of the 2-body problem lets us measure the true global
error  |w_i - y(t_i)|  of each integrator, which the 9-body problem
(with no exact solution) does not allow.
"""

import numpy as np


def newton(f, fprime, p0, tol=1e-15, i_max=50):
    """
    Newton's method (SP 13 slide 20) with the stopping criteria of slide 7:
    stop when |p_i - p_{i-1}| < tol or i = i_max.

    Returns (p, i) : the root and the number of iterations used.
    """
    p_prev = p0
    for i in range(1, i_max + 1):
        p = p_prev - f(p_prev) / fprime(p_prev)
        if abs(p - p_prev) < tol:
            return p, i
        p_prev = p
    raise RuntimeError(f"Newton's method did not converge in {i_max} iterations")


def solve_kepler(M, e, tol=1e-15):
    """Eccentric anomaly E for mean anomaly M and eccentricity e (0 <= e < 1)."""
    f = lambda E: E - e * np.sin(E) - M
    fprime = lambda E: 1.0 - e * np.cos(E)
    p0 = M if e < 0.8 else np.pi          # standard starting guess
    return newton(f, fprime, p0, tol)


def kepler_position(t, a, e, mu, M0=0.0):
    """
    Position (x, y) in the orbital plane at time t, focus at the origin,
    periapsis on the +x axis.  mu = G (m1 + m2).
    """
    n = np.sqrt(mu / a**3)                         # mean motion
    M = np.mod(M0 + n * t, 2 * np.pi)
    E, _ = solve_kepler(M, e)
    x = a * (np.cos(E) - e)
    y = a * np.sqrt(1 - e**2) * np.sin(E)
    return np.array([x, y])


def periapsis_state(a, e, mu):
    """Relative position and velocity at periapsis (start of the orbit)."""
    r_p = a * (1 - e)
    v_p = np.sqrt(mu * (1 + e) / (a * (1 - e)))    # vis-viva at periapsis
    return np.array([r_p, 0.0, 0.0]), np.array([0.0, v_p, 0.0])
