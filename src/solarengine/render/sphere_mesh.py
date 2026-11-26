import numpy as np
from ursina import Mesh

def make_uv_sphere(n_lon=128, n_lat=64, radius=0.5, flip_u=True, mirror_tex=False) -> Mesh:
    # --- узлы сетки ---
    i = np.arange(n_lon + 1)
    j = np.arange(n_lat + 1)
    u, v = np.meshgrid(i / n_lon, j / n_lat)
    if flip_u:
        u = 1 - u  # чтобы текстура была не зеркально
    lambda_ = 2 * np.pi * u + np.pi 
    phi = np.pi * v - np.pi / 2
    x = radius * np.cos(phi) * np.cos(lambda_)
    y = radius * np.sin(phi)
    z = radius * np.cos(phi) * np.sin(lambda_)
    vertices = np.stack([x, y, z], axis=2).reshape(-1, 3)
    normals = vertices / radius
    uvs = np.stack([u, v], axis=2).reshape(-1, 2)
    if mirror_tex:
        uvs[:, 0] = 1 - uvs[:, 0]
    # --- треугольники ---
    i, j = np.meshgrid(np.arange(n_lon), np.arange(n_lat))
    a = j * (n_lon + 1) + i
    b = j * (n_lon + 1) + (i + 1)
    c = (j + 1) * (n_lon + 1) + i
    d = (j + 1) * (n_lon + 1) + (i + 1)
    triangles = np.stack([a, d, b, a, c, d], axis=2).reshape(-1, 3)
    

    return Mesh(
        vertices=vertices.tolist(),
        triangles=triangles.tolist(),
        uvs=uvs.tolist(),
        normals=normals.tolist(),
    )