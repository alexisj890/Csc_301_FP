"""
Least-squares fits (SP 24 "Approximation Theory", after Burden & Faires, Ch. 8).

Order of convergence of an integrator: the global error behaves like

    err(h) ~ b h^a          (SP 24 slide 30, power-law form y = b x^a)

so  ln err = ln b + a ln h  is a straight line in (ln h, ln err) and the
slope a is the measured order (expected: Euler 1, Verlet 2, RK4 4).
We fit that line with the normal-equation solution of SP 24 slide 12.
The sums use compensated summation (SP 08).
"""

import numpy as np

from .summation import compensated_sum as S


def linear_least_squares(x, y):
    """
    Fit y = a0 + a1 x by least squares (SP 24 slide 12):

        a0 = (Sum x^2 Sum y - Sum xy Sum x) / (m Sum x^2 - (Sum x)^2)
        a1 = (m Sum xy - Sum x Sum y)       / (m Sum x^2 - (Sum x)^2)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = len(x)
    Sx, Sy, Sxx, Sxy = S(x), S(y), S(x * x), S(x * y)
    denom = m * Sxx - Sx**2
    a0 = (Sxx * Sy - Sxy * Sx) / denom
    a1 = (m * Sxy - Sx * Sy) / denom
    return a0, a1


def power_law_fit(x, y):
    """
    Fit y = b x^a by linear least squares on (ln x, ln y).
    Returns (a, b): a is the order of convergence when x = h, y = error.
    """
    a0, a1 = linear_least_squares(np.log(x), np.log(y))
    return a1, np.exp(a0)
