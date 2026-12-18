"""
Download and load state vectors from NASA JPL Horizons.

Horizons settings (documented here so the report can cite them exactly):
    EPHEM_TYPE = VECTORS, VEC_TABLE = 2 (position + velocity)
    CENTER     = 500@0  (solar-system barycenter)
    REF_PLANE  = ECLIPTIC (ecliptic and mean equinox of J2000)
    OUT_UNITS  = AU-D   (AU and AU/day)
    Time scale = TDB

The downloaded data are saved as CSV in data/ so that every experiment is
reproducible offline.
"""

import csv
import json
import os
import urllib.parse
import urllib.request

import numpy as np

from .constants import NAMES, HORIZONS_IDS, DAYS_PER_YEAR

API_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _query_one(body_id, jd_tdb):
    """Return (x, y, z, vx, vy, vz) in AU and AU/day for one body at one JD."""
    params = {
        "format": "json",
        "COMMAND": f"'{body_id}'",
        "OBJ_DATA": "'NO'",
        "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'VECTORS'",
        "CENTER": "'500@0'",
        "REF_PLANE": "'ECLIPTIC'",
        "OUT_UNITS": "'AU-D'",
        "VEC_TABLE": "'2'",
        "CSV_FORMAT": "'YES'",
        "TLIST": f"'{jd_tdb}'",
        "TIME_TYPE": "'TDB'",
    }
    url = API_URL + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as resp:
        text = json.load(resp)["result"]

    # Data lines sit between $$SOE and $$EOE:  JD, date, X, Y, Z, VX, VY, VZ,
    block = text.split("$$SOE")[1].split("$$EOE")[0].strip()
    fields = [f.strip() for f in block.split(",")]
    return [float(v) for v in fields[2:8]]


def download(jd_tdb, filename):
    """Fetch all bodies at one epoch and write data/<filename>."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "jd_tdb", "x_au", "y_au", "z_au",
                    "vx_au_per_day", "vy_au_per_day", "vz_au_per_day"])
        for name in NAMES:
            w.writerow([name, jd_tdb] + _query_one(HORIZONS_IDS[name], jd_tdb))
    return path


def load_state(filename):
    """
    Load a saved epoch and return (r, v) as (N, 3) arrays in AU and AU/yr,
    with bodies ordered as in constants.NAMES.
    """
    rows = {}
    with open(os.path.join(DATA_DIR, filename)) as f:
        for row in csv.DictReader(f):
            rows[row["name"]] = row
    r = np.array([[float(rows[n][k]) for k in ("x_au", "y_au", "z_au")]
                  for n in NAMES])
    v = np.array([[float(rows[n][k]) for k in ("vx_au_per_day", "vy_au_per_day",
                                               "vz_au_per_day")]
                  for n in NAMES])
    return r, v * DAYS_PER_YEAR          # AU/day -> AU/yr
