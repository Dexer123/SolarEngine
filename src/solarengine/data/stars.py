import numpy as np
from solarengine.data.rotation import eq_to_ecl, radec_to_vec

# [26] (SIMBAD), ICRS J2000. https://simbad.cfa.harvard.edu/simbad/
BRIGHT_STARS = { # (alpha, delta)
    "Sirius":     ("06 45 08.91728", "-16 42 58.0171"),
    "Betelgeuse": ("05 55 10.30536", "+07 24 25.4304"),
    "Rigel":      ("05 14 32.27210", "-08 12 05.8981"),
    "Canopus":    ("06 23 57.10988", "-52 41 44.3810"),
    "Polaris":    ("02 31 49.09456", "+89 15 50.7923"),
}

def hms_to_deg(hms: str) -> float:
    """'06 45 08.91728' -> градусы (RA)."""
    h, m, s = map(float, hms.split())
    return (h + m / 60 + s / 3600) * 15

def dms_to_deg(dms: str) -> float:
    """'-16 42 58.0171' -> градусы (Dec), знак - по первому символу строки."""
    sign = -1 if dms.strip()[0] == '-' else 1
    d, m, s = map(float, dms.split())
    return sign * (abs(d) + m / 60 + s / 3600)

def star_directions() -> np.ndarray:
    """(N, 3) единичные направления на звёзды в осях физики, в порядке BRIGHT_STARS."""
    star_vectors = []
    for name, (ra, dec) in BRIGHT_STARS.items():
        v = radec_to_vec(hms_to_deg(ra), dms_to_deg(dec))
        v_ecl = eq_to_ecl(v)
        star_vectors.append(v_ecl)
    return np.array(star_vectors)