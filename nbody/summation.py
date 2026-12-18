"""
Summation algorithms from SP 08 "Sums of Many Terms" (after Higham).

    S_n = sum_{i=1}^{n} x_i

Under the standard model of floating-point arithmetic,
    fl(x op y) = (x op y)(1 + delta),  |delta| <= eps/2,
recursive summation has error bound |E_n| <= gamma_{n-1} * sum |x_i|,
while compensated summation has S_hat_n = sum (1 + eta_i) x_i with
|eta_i| <= 2 eps + O(n eps^2): an error bound independent of n.
"""

import numpy as np


def recursive_sum(x):
    """Recursive (naive) summation: s = ((x1 + x2) + x3) + ... (SP 08 slide 20)."""
    s = 0.0
    for xi in x:
        s = s + xi
    return s


def pairwise_sum(x):
    """
    Pairwise (cascade / fan-in) summation (SP 08 slide 21):
    y_i = x_{2i-1} + x_{2i}, repeated on the y_i; ceil(log2 n) stages.
    """
    x = list(x)
    if len(x) == 0:
        return 0.0
    while len(x) > 1:
        y = [x[2 * i] + x[2 * i + 1] for i in range(len(x) // 2)]
        if len(x) % 2 == 1:          # n odd: carry the last term up
            y.append(x[-1])
        x = y
    return x[0]


def compensated_sum(x):
    """
    Compensated (Kahan) summation, exactly as in SP 08 slide 34.

    e holds the rounding error of the previous addition; it is added back
    into the next term so lost low-order bits are not thrown away.
    """
    s = 0.0
    e = 0.0
    for i in range(len(x)):
        temp = s
        y = x[i] + e
        s = temp + y
        e = (temp - s) + y
    s += e
    return s


SUMS = {
    "recursive": recursive_sum,
    "pairwise": pairwise_sum,
    "compensated": compensated_sum,
}


class CompensatedAccumulator:
    """
    Running compensated sum for a whole array, used for the time-stepping
    update  y_{n+1} = y_n + (increment).

    Over 10^5 - 10^6 steps we keep adding a small increment to a large
    value, which is exactly the case SP 08 warns about: each addition loses
    the low-order bits of the increment.  This applies the slide-34
    algorithm element-wise to the state vector.
    """

    def __init__(self, y0):
        self.s = np.array(y0, dtype=float)
        self.e = np.zeros_like(self.s)

    def add(self, dy):
        temp = self.s
        y = dy + self.e
        self.s = temp + y
        self.e = (temp - self.s) + y
        return self.s
