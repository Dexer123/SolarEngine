from solarengine.physics import constants as c
import numpy as np

# Источник: https://ssd.jpl.nasa.gov/astro_par.html (JPL planetary ephemeris DE440)
GM = {
    "10":  c.GM_SUN, # Sun
    "1":   22031.868551 * 1e9, # Mercury
    "2":   324858.592000 * 1e9, # Venus
    "3":   c.GM_EARTH + c.GM_MOON, # Earth + Moon
    "399": c.GM_EARTH, # Earth
    "301": c.GM_MOON, # Moon
    "4":   42828.375816 * 1e9, # Mars
    "5":   126712764.100000 * 1e9, # Jupiter
    "6":   37940584.841800 * 1e9, # Saturn
    "7":   5794556.400000 * 1e9, # Uranus
    "8":   6836527.100580 * 1e9, # Neptune
    "9":   975.500000 * 1e9, # Pluto
}

RADIUS = {
    "Sun":     696340000, # https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html
    "Moon":    1737500.0, # https://nssdc.gsfc.nasa.gov/planetary/factsheet/moonfact.html
    # https://ssd.jpl.nasa.gov/planets/phys_par.html
    "Mercury": 2439400.0,
    "Venus":   6051800.0,
    "Earth":   6371008.4,
    "Mars":    3389500.0,
    "Jupiter": 69911000,
    "Saturn":  58232000,
    "Uranus":  25362000,
    "Neptune": 24622000,
    "Pluto":   1188300.0
}

MARKER_COLORS = {
    "Sun":     "#FFF4D6",
    "Mercury": "#9C9A97",
    "Venus":   "#E8D3A2",
    "Earth":   "#4A7FC1",
    "Moon":    "#B0B0B0",
    "Mars":    "#C1440E",
    "Jupiter": "#D8B88A",
    "Saturn":  "#E3CF9B",
    "Uranus":  "#9FD8E0",
    "Neptune": "#3E66D6",
    "Pluto":   "#C9B39A",
}

NAMES_RU = {
    "Sun":     "Солнце",
    "Mercury": "Меркурий",
    "Venus":   "Венера",
    "Earth":   "Земля",
    "Moon":    "Луна",
    "Mars":    "Марс",
    "Jupiter": "Юпитер",
    "Saturn":  "Сатурн",
    "Uranus":  "Уран",
    "Neptune": "Нептун",
    "Pluto":   "Плутон"
}

def masses(codes) -> np.ndarray:
    """Выдать массив масс по массиву кодов."""
    return np.array([ GM[code] / c.G for code in codes ])