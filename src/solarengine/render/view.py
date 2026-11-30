from dataclasses import dataclass

import numpy as np

from solarengine.render.bodies import nearest_body

MIN_NEAR = 1e3  # м, минимальное значение camera.clip_plane_near
D_MIN = 1e3     # м, минимальный порог сжатия


@dataclass
class View:
    nearest: int    # индекс ближайшего тела
    near: float
    far: float
    D: float
    k: float
    unit: float


def compute_view(draw, radii, cam_pos) -> View:
    """near/far/D/k/unit для текущего кадра."""
    i, d_surface = nearest_body(draw, radii, cam_pos)
    rel = draw - cam_pos
    d_center = np.linalg.norm(rel[i])
    d_max = np.linalg.norm(rel, axis=1).max()
    near = max(0.1 * d_surface, MIN_NEAR)
    D = max(D_MIN, 2 * d_center)
    k = D
    far = 2 * (D + k * np.log(max(d_max, D) / D))
    return View(nearest=i, near=near, far=far, D=D, k=k, unit=near)