import numpy as np

INSIDE, EDGE, OUTSIDE = "inside", "edge", "outside"

def hill_radius(pos, mass, c):
    """Радиус сферы Хилла тела c и индекс его "главного" тела.
    Главное - среди тел МАССИВНЕЕ c то, у кого больше приливный вклад M/d^3.
    Если массивнее c никого нет (Солнце) - (None, None)."""
    d = np.linalg.norm(pos - pos[c], axis=1)
    candidates = np.where(mass > mass[c])[0]
    if len(candidates) == 0:
        return None, None
    p = candidates[np.argmax(mass[candidates] / d[candidates] ** 3)]
    r_H = d[p] * (mass[c] / (3 * mass[p])) ** (1/3)
    return r_H, p

def hill_zone(r, r_H):
    """INSIDE (< 0.5*r_H), EDGE (0.5...1), OUTSIDE (> r_H)."""
    if r < 0.5 * r_H:
        return INSIDE
    elif r < r_H:
        return EDGE
    else:
        return OUTSIDE