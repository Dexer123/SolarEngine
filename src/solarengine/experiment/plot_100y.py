import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from solarengine.physics import constants as c


COLORS = {"verlet": "C0", "rk4": "C1", "euler": "C3"}   # один метод - один цвет везде
OUT = Path("docs/img")

def load_energy(path):
    """Вернуть (t_лет, |dE|, dE_со_знаком) без точки t = 0."""
    data = np.load(path)
    t_years = data["t"] / c.YEAR
    dE = data["dE"]
    return t_years[1:], np.abs(dE[1:]), dE[1:]

runs = [
    ("results/verlet_1h_36500d.npz", "Верле, dt = 1 ч", "verlet"),
    ("results/rk4_4h_36500d.npz",    "RK4, dt = 4 ч",   "rk4"),
]

fig, ax = plt.subplots(figsize=(10, 5))
for path, label, method in runs:
    t, dE_abs, _ = load_energy(path)
    ax.plot(t, dE_abs, label=label, color=COLORS[method], lw=0.8)

ax.set_yscale("log")
ax.set_xlabel("Время, годы")
ax.set_ylabel("|ΔE / E₀|")
ax.set_title("Ошибка энергии за 100 лет при равной стоимости шага")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig(OUT / "energy_verlet_rk4_100y.png", dpi=200, bbox_inches="tight")


fig, ax = plt.subplots(figsize=(10, 5))
for path, label, method in runs:
    t, dE_abs, _ = load_energy(path)
    ax.plot(t, dE_abs, label=label, color=COLORS[method], lw=0.8)

# --- ориентир "рост ~ t" ---
t_rk, dE_rk, _ = load_energy("results/rk4_4h_36500d.npz")
k = dE_rk[-1] / t_rk[-1]
ax.plot(t_rk, k * t_rk, "k--", lw=1, label="∝ t (линейный дрейф)")

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Время, годы")
ax.set_ylabel("|ΔE / E₀|")
ax.set_title("Ошибка энергии за 100 лет при равной стоимости шага")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig(OUT / "energy_verlet_rk4_100y_loglog.png", dpi=200, bbox_inches="tight")


fig, ax = plt.subplots(figsize=(10, 5))
t, _, dE_signed = load_energy("results/euler_1h_36500d.npz")
ax.plot(t, dE_signed, color=COLORS["euler"], label="Эйлер, dt = 1 ч")

# шкала ЛИНЕЙНАЯ - set_yscale не вызываем
ax.set_xlabel("Время, годы")
ax.set_ylabel("(E − E₀) / |E₀|")
ax.set_title("Ошибка энергии метода Эйлера за 100 лет")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig(OUT / "energy_euler_100y.png", dpi=200, bbox_inches="tight")



d = np.load("results/summary/position_error_all.npz")
T_years = d["T_days"] / 365.25
method, dt_h, err = d["method"], d["dt_hours"], d["err_km"]

series = [
    ("verlet", 1,  "Верле, 1 ч",  "-"),
    ("verlet", 24, "Верле, 24 ч", ":"),
    ("rk4",    1,  "RK4, 1 ч",    "-"),
    ("rk4",    4,  "RK4, 4 ч (совпадает с 1 ч)",    "--"),
]

fig, ax = plt.subplots(figsize=(8, 6))
for m, step, label, style in series:
    sel = (method == m) & np.isclose(dt_h, step)
    order = np.argsort(T_years[sel])
    ax.plot(T_years[sel][order], err[sel][order], style, marker="o",
            color=COLORS[m], label=label)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Интервал интегрирования, годы")
ax.set_ylabel("Ошибка положения Земли относительно JPL Horizons, км")
ax.set_title("Ошибка положения Земли при разных методах интегрирования")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.savefig(OUT / "position_error_vs_time.png", dpi=200, bbox_inches="tight")

plt.show()