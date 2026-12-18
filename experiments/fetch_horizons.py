"""
Step 0: download initial conditions and the 1-year check point from JPL Horizons.

Epoch t0 = 2025-01-01 00:00 TDB  (JD 2460676.5)
Check t1 = t0 + 1 Julian year     (JD 2461041.75)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nbody.horizons import download

JD0 = 2460676.5
JD1 = JD0 + 365.25

if __name__ == "__main__":
    print("wrote", download(JD0, "horizons_t0.csv"))
    print("wrote", download(JD1, "horizons_t1.csv"))
