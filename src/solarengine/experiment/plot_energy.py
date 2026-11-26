import numpy as np
import matplotlib.pyplot as plt
from solarengine.physics import constants as c


runs = [
    ("results/verlet_1h_365d.npz", "Верлет 1 ч"),
    ("results/euler_1h_365d.npz", "Эйлер 1 ч"),
    ("results/verlet_24h_365d.npz", "Верлет 24 ч"),
]

# ---------- график 1: все методы, лог-шкала ----------
fig, ax = plt.subplots(figsize=(10, 5))
for filename, label in runs:
    data = np.load(filename)
    t_days = data["t"] / c.DAY
    dE = data["dE"]
    ax.plot(t_days[1:], dE[1:], label=label)

ax.set_yscale("log")
ax.set_xlabel("Время (сутки)")
ax.set_ylabel("Относительная погрешность энергии |ΔE / E₀|")
ax.legend()
ax.grid(True)
ax.set_title("Сравнение методов интегрирования")
fig.savefig("docs/img/energy_methods_1y.png", dpi=200, bbox_inches="tight")

# ---------- график 2: Верлет 1 ч, линейная шкала ----------
fig2, ax2 = plt.subplots(figsize=(10, 5))

data = np.load("results/verlet_1h_365d.npz")
t_days = data["t"] / c.DAY
T_mercury = 87.9691  # Период Меркурия (сидерический период) в сутках
dE = data["dE"]
first_orbit = t_days < T_mercury
i_peak = np.argmax(dE[first_orbit])
t_peak = t_days[i_peak]
ax2.axvline(t_peak, color="red", linestyle="--", alpha=0.5, label="Первый пик")
k = 1
while t_peak + k * T_mercury <= t_days[-1]:
    ax2.axvline(t_peak + k * T_mercury, color="blue", linestyle="--", alpha=0.5)
    k += 1
ax2.plot(t_days[1:], dE[1:], label="Верлет 1 ч")
ax2.set_xlabel("Время (сутки)")
ax2.set_ylabel("Относительная погрешность энергии |ΔE / E₀|")
ax2.legend()
ax2.grid(True)
ax2.set_title("Верлет 1 ч")
fig2.savefig("docs/img/energy_verlet_1h_1y.png", dpi=200, bbox_inches="tight")

plt.show()

