import numpy as np
from ursina import Mesh

def make_ring(r_in, r_out, n=256) -> Mesh:
    """Кольцо в плоскости y = 0 (экватор модели, +y - полюс). r_in, r_out - в единицах модели."""
    # --- вершины: ряд 0 - внутренний, ряд 1 - внешний, в каждом n+1 штук ---
    i = np.arange(n + 1)
    theta = 2 * np.pi * i / n
    x_in, z_in = r_in * np.cos(theta), r_in * np.sin(theta)
    x_out, z_out = r_out * np.cos(theta), r_out * np.sin(theta)
    y = np.zeros_like(x_in)
    vertices = np.vstack((np.column_stack((x_in, y, z_in)),
                          np.column_stack((x_out, y, z_out))))

    # --- uv: у внутренних u = 0, у внешних u = 1, v = 0.5 у всех ---
    uv_in  = np.column_stack((np.zeros(n + 1), np.full(n + 1, 0.5)))
    uv_out = np.column_stack((np.ones(n + 1), np.full(n + 1, 0.5)))
    uvs = np.vstack((uv_in, uv_out))

    # --- треугольники: по 2 на сегмент ---
    k = np.arange(n)
    a = k
    b = k + 1 
    c = k + n + 1
    d = k + n + 2
    triangles = np.stack([a, d, b, a, c, d], axis=1).reshape(-1, 3)

    return Mesh(vertices=vertices.tolist(),
                triangles=triangles.tolist(),
                uvs=uvs.tolist())