import numpy as np

def first_contacts(pos0, pos1, radius):
    """Касания, за шаг pos0 -> pos1 (движение внутри шага - по прямой).
    Возвращает список (i, j, s) по возрастанию s; s in [0, 1] - доля шага в момент касания. s = 0 означает 'перекрыты с начала шага'"""
    i, j = np.triu_indices(len(radius), k=1)     # все пары, как в total_energy
    r0 = pos0[j] - pos0[i]                       # (P, 3)
    d = (pos1[j] - pos1[i]) - r0                 # delta
    R = radius[i] + radius[j]
    a, b, c = (d * d).sum(axis=1), (r0 * d).sum(axis=1), (r0 * r0).sum(axis=1) - R**2
    overlap = c < 0
    disc = b**2 - a * c
    enter = (c >= 0) & (b < 0) & (a > 0) & (disc >= 0)

    s_enter = (-b[enter] - np.sqrt(disc[enter])) / a[enter]
    keep = s_enter <= 1


    ii = np.concatenate([i[overlap], i[enter][keep]])
    jj = np.concatenate([j[overlap], j[enter][keep]])
    ss = np.concatenate([np.zeros(np.sum(overlap)), s_enter[keep]])

    order = np.argsort(ss)
    return list(zip(ii[order], jj[order], ss[order]))
