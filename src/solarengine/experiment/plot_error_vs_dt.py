import numpy as np
import matplotlib.pyplot as plt


data = np.load("results/summary/position_error_365d.npz")
dt = np.asarray(data["dt_hours"])
err = data["err_km"]
method = data["method"]

idx = np.argsort(dt)
dt, err, method = dt[idx], err[idx], method[idx]

dt_grid = np.logspace(np.log10(dt.min()), np.log10(dt.max()), 200)
C, F = data["C"], data["F"]

err_model = F + C * dt_grid ** 2
numeric_error = C * dt_grid ** 2

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(dt, err, "o", label="Результаты моделирования")
ax.plot(dt_grid, err_model, label=f"Модельная ошибка ≈ {F:.1f} км")
ax.plot(dt_grid, numeric_error, "--", label="Численная ошибка ∝ dt²")
ax.axhline(F, color="red", linestyle="--", alpha=0.5, label=f"Модельная ошибка ≈ {F:.1f} км")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Шаг интегрирования dt, ч")
ax.set_ylabel("Ошибка положения Земли через 1 год, км")
ax.set_title("Зависимость ошибки положения от шага интегрирования")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
fig.savefig("docs/img/position_error_vs_dt.png", dpi=200, bbox_inches="tight")
plt.show()