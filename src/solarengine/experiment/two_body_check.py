import numpy as np
from solarengine.physics import constants as c
from solarengine.physics.gravity import accelerations, total_energy
from solarengine.physics.integrators import rk4_step, verlet_step, euler_step

# ---------- 1. Начальные условия ----------
# 0 - Sun, 1 - Earth
mass = np.array([c.M_SUN, c.M_EARTH], dtype=np.float64)

SPEED_FACTOR = .9
mu = c.GM_SUN + c.GM_EARTH
v_rel = np.sqrt(mu / c.AU) * SPEED_FACTOR
k_earth = c.GM_SUN   / mu   # ~ 1
k_sun   = c.GM_EARTH / mu   # ~ 3e-6

v_earth =  v_rel * k_earth
v_sun   = -v_rel * k_sun
print(f"{SPEED_FACTOR=}\nv_rel={v_rel/1000:.2f}\nv_earth = {v_earth/1000:.2f} км/с\nСуммарный импульс = {c.M_SUN*v_sun + c.M_EARTH*v_earth}\nИмпульс земли = {c.M_EARTH*v_earth}")

pos = np.array([
    [0, 0, 0],
    [c.AU, 0, 0]],
    dtype=np.float64)

vel = np.array([
    [0, v_sun, 0],
    [0, v_earth, 0]],
    dtype=np.float64)

# ---------- 2. Проверка гравитации ----------
acc = accelerations(pos, mass)
print(f"acc[1] = {np.linalg.norm(acc[1]):.2e} м/с²")

# ---------- 3. Запомнить старт ----------
E0 = total_energy(pos, vel, mass)
pos0 = pos.copy()

# ---------- 4. Цикл ----------
a = c.AU * mu / (2*mu - v_rel*v_rel*c.AU)
T = 2 * np.pi * np.sqrt(a**3 / mu) # период обращения Земли вокруг Солнца

dE_max = 0.0
n_steps = round(T / c.HOUR / 32)
dt = T / n_steps
print(f"Количество шагов = {n_steps}\nПериод T в сутках {T/c.DAY}\nШаг {T/n_steps/c.HOUR} ч")
for step in range(n_steps):
    pos, vel, acc = rk4_step(pos, vel, acc, mass, dt)
    E = total_energy(pos, vel, mass)
    dE_signed = (E - E0) / abs(E0)
    dE_not_abs = (E - E0) / abs(E0)
    dE_max = max(dE_max, abs(dE_signed))
    if step % (30*24) == 0:
        r = np.linalg.norm(pos[1] - pos[0]) / c.AU
        print(f"{(step+1)*dt/c.DAY:.0f} дн., {r:.10f} а.е., {dE_signed:.2e}, {dE_not_abs:.2e}")
# ---------- 5. Итог ----------
print(f"Расстояние от начальной точки: {np.linalg.norm(pos[1] - pos0[1]) / 1000:.0f} км\n{dE_max=}")
