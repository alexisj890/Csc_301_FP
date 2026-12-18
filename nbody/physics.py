"""
Newtonian N-body model of the Sun and the 8 planets.

Newton's second law plus the universal law of gravitation give, for body i,

    d r_i / dt = v_i
    d v_i / dt = a_i = G * sum_{j != i} m_j (r_j - r_i) / |r_j - r_i|^3

That is 9 bodies x 3 coordinates x (position, velocity) = 54 first-order
ODEs, written as the initial value problem  y' = f(t, y),  y(t0) = y0.

Total energy  E = K + U  is conserved by the exact solution:

    K = sum_i  (1/2) m_i |v_i|^2
    U = - sum_{i<j} G m_i m_j / |r_i - r_j|

so the relative energy error |E(t) - E(0)| / |E(0)| measures how far a
numerical method has strayed from the true dynamics.
"""

import numpy as np

from .constants import G, MASSES
from .summation import SUMS


def accelerations(r, m=MASSES, G=G):
    """
    Gravitational acceleration of every body, shape (N, 3).

    Vectorized with NumPy: diff[i, j] = r_j - r_i for all pairs at once.
    The self-interaction (i == j) has diff = 0 and is masked out.
    """
    diff = r[np.newaxis, :, :] - r[:, np.newaxis, :]       # (N, N, 3)
    dist2 = np.sum(diff**2, axis=2)                        # (N, N)
    np.fill_diagonal(dist2, 1.0)                           # avoid 0/0
    inv_d3 = dist2**-1.5
    np.fill_diagonal(inv_d3, 0.0)                          # no self-force
    return G * np.einsum("ij,ijk->ik", m[np.newaxis, :] * inv_d3, diff)


def pack(r, v):
    """(r, v) -> state vector y of length 6N."""
    return np.concatenate([r.ravel(), v.ravel()])


def unpack(y):
    """State vector y -> (r, v), each shape (N, 3)."""
    n = y.size // 6
    return y[:3 * n].reshape(n, 3), y[3 * n:].reshape(n, 3)


def f(t, y, m=MASSES):
    """Right-hand side of the IVP y' = f(t, y) for bodies with masses m."""
    r, v = unpack(y)
    return pack(v, accelerations(r, m))


def energy_terms(r, v, m=MASSES, G=G):
    """
    Individual terms of E = K + U as a flat array, so the *summation*
    method can be chosen separately (SP 08 experiment).
    """
    kinetic = 0.5 * m * np.sum(v**2, axis=1)
    i, j = np.triu_indices(len(m), k=1)
    potential = -G * m[i] * m[j] / np.linalg.norm(r[i] - r[j], axis=1)
    return np.concatenate([kinetic, potential])


def total_energy(r, v, method="compensated"):
    """Total energy E = K + U, summed with a method from summation.SUMS."""
    return SUMS[method](energy_terms(r, v))


def to_com_frame(r, v, m=MASSES):
    """
    Shift to the center-of-mass frame (total momentum = 0).

    Horizons gives barycentric vectors for the *real* solar system
    (including moons, dwarf planets, ...).  With only our 9 bodies the
    barycenter and momentum differ slightly, so we re-center to stop the
    whole system from drifting.
    """
    M = m.sum()
    r_cm = (m[:, None] * r).sum(axis=0) / M
    v_cm = (m[:, None] * v).sum(axis=0) / M
    return r - r_cm, v - v_cm
