from dataclasses import dataclass
import numpy as np
from solarengine.physics import constants as c

@dataclass(frozen=True)
class Preset:
    name: str                      # для HUD
    kind: str                      # "rocky" | "gas" | "star" | ...
    mass: float                    # кг
    density: float | None = None   # кг/м^3 - если задана, радиус из неё
    radius: float | None = None    # м - где rho != const (звёзды, вырожденные объекты)
    texture: str = "2k_mars.jpg"
    color: str = "#FFFFFF"         # маркер; у звёзд ещё и оттенок текстуры
    emissive: bool = False         # светится сам (без sun_lit_shader)

    def radius_m(self, mass=None) -> float:
        if self.radius is not None:
            return self.radius
        if self.density is not None:
            return radius_from(mass if mass is not None else self.mass, self.density)
        raise ValueError("No radius or density specified")
    

def radius_from(m, rho):
    return np.cbrt(3 * m / (4 * np.pi * rho))

PRESETS = [
    # (название, масса, плотность, текстура, цвет маркера, светится сам)
    Preset("Земля",  "rocky", c.M_EARTH, density=5514,
           texture="2k_earth_daymap.jpg", color="#4A7FC1"),
    Preset("Звезда", "star",  c.M_SUN,   radius=695_700e3,
           texture="2k_sun.jpg", color="#FFF4D6", emissive=True),
    Preset("Зонд",   "probe", 1000.0,    radius=10.0, color="#FFFFFF"),
]
