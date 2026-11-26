import time
import numpy as np
from pathlib import Path
from solarengine.physics import constants as c
from solarengine.data.horizons import load_codes, load_initial_conditions
from solarengine.data.bodies import masses
from solarengine.physics.gravity import accelerations, total_energy
from solarengine.physics.integrators import verlet_step, euler_step, rk4_step

# ---------- данные ----------
names, pos, vel = load_initial_conditions("data/solar_system_2026-11-21.json")
codes = load_codes("data/solar_system_2026-11-21.json")
mass = masses([codes[n] for n in names])

# ---------- параметры ----------
DT_HOURS = 1 * 4
dt = c.HOUR * DT_HOURS
T_days = 365 * 10
n_steps = int(T_days * c.DAY / dt)
record_every = int(c.DAY / dt)
method = "rk4"  # "verlet" или "euler" или "rk4"

print(f"DT_HOURS = {DT_HOURS}, dt = {dt:g} с, T = {T_days} дн, n_steps = {n_steps}, record_every = {record_every}, method = {method}")
assert n_steps * dt == T_days * c.DAY, "dt не делит интервал"
assert record_every * dt == c.DAY, "dt не делит сутки"

# ---------- старт ----------
acc = accelerations(pos, mass)
E0 = total_energy(pos, vel, mass)
P0 = np.sum(mass[:, np.newaxis] * vel, axis=0)
scale = np.sum(np.linalg.norm(mass[:, np.newaxis] * vel, axis=1))
step_fn = {"verlet": verlet_step, "euler": euler_step, "rk4": rk4_step}[method]
t_hist = [0.0]
dE_hist = [0.0]
dE_max = 0.0

t_start = time.perf_counter()
for step in range(n_steps):
    pos, vel, acc = step_fn(pos, vel, acc, mass, dt)
    # E = total_energy(pos, vel, mass)
    # dE_signed = (E - E0) / abs(E0)
    # dE_max = max(dE_max, abs(dE_signed))
    # if (step + 1) % record_every == 0:
    #     t_hist.append((step + 1) * dt)
    #     dE_hist.append(dE_signed)
t_elapsed = time.perf_counter() - t_start
dP = np.linalg.norm(np.sum(mass[:, np.newaxis] * vel, axis=0) - P0) / scale

# ---------- итог ----------
# print(f"dE в конце: {dE_signed:.2e}")
print(f"dE max: {dE_max:.2e}")
print(f"|P - P0| / Σ|mv|: {dP:.2e}")
print(f"Время расчета: {t_elapsed:.2f} с")

# results_dir = Path("results")
# results_dir.mkdir(parents=True, exist_ok=True)
# np.savez(f"{results_dir}/{method}_{DT_HOURS}h_{T_days}d.npz", 
#          t=t_hist, dE=dE_hist, dE_max=dE_max, t_elapsed=t_elapsed, dP=dP, dt=dt, T_days=T_days, pos_end=pos, vel_end=vel, method=method, names=names)
