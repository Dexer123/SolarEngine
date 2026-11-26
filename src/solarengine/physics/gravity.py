import numpy as np
from .constants import G

def accelerations(pos: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Вычисляет гравитационные ускорения для N тел в 3D-пространстве.
    a_i = G * sum_{j!=i} m_j (r_j - r_i) / |r_j - r_i|^3. Возвращает (N, 3)."""
    
    diff = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    
    term = mass[np.newaxis, :, np.newaxis] * diff / dist[:, :, np.newaxis]**3
    return G * np.sum(term, axis=1)
    
      

def total_energy(pos, vel, mass) -> float:
    """Вычисляет полную механическую энергию системы N тел.
    E = sum 1/2 m v^2 - G * sum_{i<j} m_i m_j / r_ij"""
    v_sq = np.sum(vel**2, axis=1)
    kinetic = 0.5 * np.sum(mass * v_sq)
    
    i, j = np.triu_indices(len(mass), k=1)
    r_ij = np.linalg.norm(pos[j] - pos[i], axis=1)
    
    potential = -G * np.sum(mass[i] * mass[j] / r_ij)

    return float(kinetic + potential)