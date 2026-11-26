import numpy as np

J2000_JD = 2451545.0
EPS = np.radians(84381.448 / 3600)   # наклон эклиптики J2000

# [21] (pck00011.tpc), BODY3_NUT_PREC_ANGLES: (фаза, скорость за век) в градусах, для E1...E13
MOON_E = [
    (125.045,  -1935.5364525), (250.089,  -3871.0729050), (260.008, 475263.3328725),
    (176.625, 487269.6299850), (357.529,  35999.0509575), (311.589, 964468.4993100),
    (134.963, 477198.8693250), (276.617,  12006.3007650), ( 34.226,  63863.5132425),
    ( 15.134,  -5806.6093575), (119.743,    131.8406400), (239.961,   6003.1503825),
    ( 25.053, 473327.7964200),
]
# [21] (pck00011.tpc), BODY301_NUT_PREC_RA / _DEC / _PM - по 13 коэффициентов, i-й при E_i
MOON_RA  = [-3.8787, -0.1204,  0.0700, -0.0172, 0.0,     0.0072,  0.0,     0.0,     0.0,    -0.0052, 0.0,    0.0,     0.0043]
MOON_DEC = [ 1.5419,  0.0239, -0.0278,  0.0068, 0.0,    -0.0029,  0.0009,  0.0,     0.0,     0.0008, 0.0,    0.0,    -0.0009]
MOON_PM  = [ 3.5610,  0.1208, -0.0642,  0.0158, 0.0252, -0.0066, -0.0047, -0.0046,  0.0028,  0.0052, 0.0040, 0.0019, -0.0044]

# Элементы вращения, градусы; dalpha, ddelta - за юлианский век T, Wdot - за сутки d
#            (alpha0,      dalpha/T,     delta0,      ddelta/T,     W0,          Wdot)
ROT = {
    # [21] (pck00011.tpc), значения из отчёта МАС 2009 (в отчёте 2015 Земли нет)
    "Earth":   (0.00,        -0.641,       90.00,       -0.557,       190.147,     360.9856235),
    "Moon":   (269.9949,      0.0031,      66.5392,      0.0130,      38.3213,     13.17635815),
    # [20] (отчёт МАС) Табл. 1
    "Sun":     (286.13,       0.0,         63.87,        0.0,         84.176,      14.1844000),
    "Mercury": (281.0103,    -0.0328,      61.4155,     -0.0049,      329.5988,    6.1385108),
    "Venus":   (272.76,       0.0,         67.16,        0.0,         160.20,     -1.4813688),
    "Mars":    (317.269202,  -0.10927547,  54.432516,   -0.05827105,  176.049863,  350.891982443297),
    "Jupiter": (268.056595,  -0.006499,    64.495303,    0.002413,    284.95,      870.5360000),
    "Saturn":  (40.589,      -0.036,       83.537,      -0.004,       38.90,       810.7939024),
    "Uranus":  (257.311,      0.0,        -15.175,       0.0,         203.81,     -501.1600928),
    "Neptune": (299.36,       0.0,         43.46,        0.0,         249.978,     541.1397757),
    # [20] (отчёт МАС) Табл. 3 (положительный полюс)
    "Pluto":   (132.993,      0.0,        -6.163,        0.0,         302.695,     56.3625225),
}

# Периодические поправки [20] (отчёт МАС) Табл. 1 (отброшены члены < 0.01 град: Меркурий, Юпитер, мелкие у Марса)
# (к чему, функция, амплитуда, фаза, скорость аргумента за век T), углы в градусах
#   поправка = амплитуда * func(фаза + скорость * T)
PERIODIC = {
    "Mars": [
        ("ra",  "sin", 0.419057,  79.398797, 0.5042615),
        ("dec", "cos", 1.591274, 166.325722, 0.5042615),
        ("w",   "sin", 0.584542,  95.391654, 0.5042615),
    ],
    "Neptune": [   # N = 357.85 + 52.316*T
        ("ra",  "sin",  0.70, 357.85, 52.316),
        ("dec", "cos", -0.51, 357.85, 52.316),
        ("w",   "sin", -0.48, 357.85, 52.316),
    ],
}
PERIODIC["Moon"] = []
for key, func, coefs in (("ra", "sin", MOON_RA), ("dec", "cos", MOON_DEC), ("w", "sin", MOON_PM)):
    for (phase, rate), amp in zip(MOON_E, coefs):
        if amp != 0.0:
            PERIODIC["Moon"].append((key, func, amp, phase, rate))

LON_OFFSET = {"Pluto": 180.0}

def eq_to_ecl(v):
    """Вектор из экваториальных ICRF в эклиптические J2000."""
    return np.array([v[0], v[1] * np.cos(EPS) + v[2] * np.sin(EPS), -v[1] * np.sin(EPS) + v[2] * np.cos(EPS)])

def radec_to_vec(ra_deg, dec_deg):
    """Единичный вектор по прямому восхождению и склонению (градусы), экваториальные оси ICRS."""
    ra_rad = np.radians(ra_deg)
    dec_rad = np.radians(dec_deg)
    return np.array([np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)])


# [25] (Hipparcos), т. 1, разд. 1.5.3 (стр 135 в pdf)
# [25] Знач. 1.5.9
GAL_ALPHA = 192.85948 
GAL_DELTA = 27.12825
# [25] Знач. 1.5.10
GAL_L_NODE = 32.93192

GAL_NORTH_POLE = (GAL_ALPHA, GAL_DELTA)


def galactic_frame() -> np.ndarray:
    """(3, 3): строки x_gal (центр Галактики), y_gal (l = 90 град), z_gal (сев. полюс Галактики)
    в осях физики (эклиптика J2000)."""
    p = radec_to_vec(*GAL_NORTH_POLE)
    Q = np.array([-np.sin(np.radians(GAL_ALPHA)), np.cos(np.radians(GAL_ALPHA)), 0])
    x_gal = np.cos(np.radians(-GAL_L_NODE)) * Q + np.sin(np.radians(-GAL_L_NODE)) * np.cross(p, Q)
    y_gal = np.cross(p, x_gal)
    return np.array([eq_to_ecl(x_gal), eq_to_ecl(y_gal), eq_to_ecl(p)])

def body_frame(name, jd) -> np.ndarray:
    """(3, 3): строки x_b (долгота 0), y_b (90 в.д.), z_b (сев. полюс) в осях физики."""
    d = jd - J2000_JD
    T = d / 36525
    alpha0, dalpha, delta0, ddelta, W0, Wdot = ROT[name]
    corr = {"ra": 0.0, "dec": 0.0, "w": 0.0}
    for target, func, amp, phase, rate in PERIODIC.get(name, []):
        f = np.sin if func == "sin" else np.cos
        corr[target] += amp * f(np.radians(phase + rate * T))
    alpha = np.radians(alpha0 + dalpha * T + corr["ra"])
    delta = np.radians(delta0 + ddelta * T + corr["dec"])
    W = np.radians((W0 + Wdot * d + corr["w"] + LON_OFFSET.get(name, 0)) % 360) 
    p = np.array([np.cos(alpha) * np.cos(delta), np.sin(alpha) * np.cos(delta), np.sin(delta)])
    Q = np.array([-np.sin(alpha), np.cos(alpha), 0])
    z_b = p
    x_b = np.cos(W) * Q + np.sin(W) * np.cross(p, Q)
    y_b = np.cross(z_b, x_b)
    return np.array([eq_to_ecl(x_b), eq_to_ecl(y_b), eq_to_ecl(z_b)])
