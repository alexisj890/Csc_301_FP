"""
Physical constants and body data for the solar-system N-body model.

Units used throughout the project
---------------------------------
    length : astronomical unit (AU)
    time   : Julian year (yr) = 365.25 days
    mass   : solar mass (M_sun)

In these units Kepler's third law for a massless planet on a 1 AU circular
orbit gives a period of exactly 1 yr when G = 4*pi^2.  The IAU value of
G*M_sun (Gaussian gravitational constant k) differs from 4*pi^2 by about
3.8e-5 relative.  That difference is a *modeling* error, not a numerical
one, and it shows up when we compare against JPL Horizons after one year,
so both values are kept here.
"""

import numpy as np

DAYS_PER_YEAR = 365.25

# Gaussian gravitational constant, AU^(3/2) M_sun^(-1/2) day^(-1)
K_GAUSS = 0.01720209895

G_KEPLER = 4.0 * np.pi**2                    # textbook value, AU^3 / (M_sun yr^2)
G_IAU = (K_GAUSS * DAYS_PER_YEAR) ** 2       # IAU value,      AU^3 / (M_sun yr^2)

G = G_IAU                                    # value used by default

# Gravitational parameters GM (km^3/s^2) from the JPL DE440 ephemeris
# (Park et al. 2021).  For planets with moons we use the *system* value
# (planet + moons) and follow the system barycenter in Horizons, which is
# the correct point-mass approximation for that system as seen from afar.
_GM_KM3_S2 = {
    "Sun":     132712440041.279419,
    "Mercury": 22031.868551,
    "Venus":   324858.592000,
    "Earth":   403503.235502,      # Earth-Moon barycenter (Earth + Moon)
    "Mars":    42828.375816,
    "Jupiter": 126712764.100000,
    "Saturn":  37940584.841800,
    "Uranus":  5794556.400000,
    "Neptune": 6836527.100580,
}

NAMES = list(_GM_KM3_S2.keys())

# Masses in solar masses: m_i = GM_i / GM_sun
MASSES = np.array([_GM_KM3_S2[n] / _GM_KM3_S2["Sun"] for n in NAMES])

# JPL Horizons target IDs: 10 = Sun, 1..8 = planetary system barycenters
HORIZONS_IDS = {
    "Sun": "10", "Mercury": "1", "Venus": "2", "Earth": "3", "Mars": "4",
    "Jupiter": "5", "Saturn": "6", "Uranus": "7", "Neptune": "8",
}
