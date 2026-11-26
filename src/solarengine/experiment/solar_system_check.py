import numpy as np
import solarengine.physics.constants as c
import solarengine.data.bodies as bodies
from pathlib import Path
from solarengine.data.horizons import load_initial_conditions, download_initial_conditions, load_codes

path = "data/solar_system_2026-11-21_2.json"
if not Path(path).exists():
    download_initial_conditions("2026-11-21", path)
names, pos, vel = load_initial_conditions(path)
codes = load_codes("data/solar_system_2026-11-21.json")
mass = bodies.masses([codes[n] for n in names])
for i, m in enumerate(mass):
    print(f"{names[i]}: {m / mass[names.index("Earth")]:.5f} of earth")
    
    
p = mass[:, np.newaxis] * vel
P = np.sum(p, axis=0)
scale = np.linalg.norm(p, axis=1).sum()

print(f"\nСуммарный импульс: {np.linalg.norm(P)} кг·м/с")
print(f"Масштаб: {scale} кг·м/с")
print(f"Отношение: {np.linalg.norm(P) / scale}\n")


R = np.sum(mass[:, np.newaxis] * pos, axis=0)/ mass.sum()

print(f"Центр масс: {np.linalg.norm(R) / 1000} км")
