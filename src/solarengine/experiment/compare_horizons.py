import numpy as np
from pathlib import Path
from solarengine.data.horizons import load_initial_conditions, load_jd
from solarengine.physics import constants as c

refs = {}
for p in Path("data").glob("*.json"): 
    refs[load_jd(p)] = p
    
start_json = Path("data/solar_system_2026-11-21.json")
jd0 = load_jd(start_json)

dts = []
errs = []
methods = []
T_list = []
print(f"Сравнение результатов интегрирования с точными данными JPL Horizons\njd0 = {jd0:.1f}")
for path in sorted(Path("results").glob("*.npz"), key=lambda p: np.load(p)["dt"]):
    data = np.load(path)
    T_days = data["T_days"]
    jd_end = jd0 + T_days
    if jd_end not in refs:
        print(f"Пропускаю {path.name}: нет опорных данных для jd_end = {jd_end:.1f}")
        continue
    names_ref, pos_ref, _ = load_initial_conditions(refs[jd_end])

    dt = data["dt"]
    names = list(data["names"])
    assert names == names_ref, f"Порядок тел не совпадает: {names} != {names_ref}"
    i = names.index("Earth")
    err_km = np.linalg.norm(data["pos_end"][i] - pos_ref[i]) / 1000
    print(f"{path.name}: метод={str(data["method"])}, dt={dt/c.HOUR:g} ч, err={err_km:.3f} км")
    dts.append(dt)
    errs.append(err_km)
    methods.append(str(data["method"]))
    T_list.append(T_days)

dt_hours = np.array(dts) / c.HOUR
x = dt_hours ** 2
y = np.array(errs)
T = np.array(T_list)
mask = (np.array(methods) == "verlet") & (dt_hours <= 1) & (T == 365)
if mask.sum() >= 2:
    C, F = np.polyfit(x[mask], y[mask], 1)
    print(f"Модельная ошибка: err ≈ {F:.1f} км + {C:.3e} * dt² (dt в часах)")

    results_dir = Path("results/summary")
    results_dir.mkdir(parents=True, exist_ok=True)
    np.savez(results_dir / "position_error_365d.npz", dt_hours=dt_hours[mask], C=C, F=F, err_km=y[mask], method=np.array(methods)[mask])
else:
    print("мало точек для подгонки, пропускаю")

rows = [T, methods, dt_hours, errs]

print("\nСводная таблица ошибок:\n T (дн)  метод   dt (ч)   err (км)")
for row in sorted(zip(*rows), key=lambda r: (r[0], r[1], r[2])):
    if row[1] == "verlet" and row[2] < 1:
        continue
    print(f"{row[0]:>6} {row[1]:>6} {row[2]:>6.2f} {row[3]:>10.3f}")
    
np.savez("results/summary/position_error_all.npz",
          T_days=T, method=np.array(methods),
          dt_hours=dt_hours, err_km=y)