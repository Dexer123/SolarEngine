import numpy as np
from ursina import Entity, Text, Vec2, Vec3, camera, window, color

from solarengine.render.bodies import expected_disk_px, to_ursina, ursina_to_phys

MARKER_PX = 4
LABEL_MAX_PX = 50

def create_markers(names, colors):
    markers = {}
    for name, body_color in zip(names, colors):
        marker = Entity(model='quad', texture="circle", color=color.hex(body_color), unlit=True)
        marker.setDepthWrite(False)
        marker.setBillboardPointEye(0)
        markers[name] = marker
    return markers

def create_labels(names, ru_names):
    labels = {}
    for name, ru_name in zip(names, ru_names):
        label = Text(text=ru_name, origin=(-0.5, 0), scale=0.5, color=color.white)
        labels[name] = label
    return labels

def px_to_world(px, z):
    """Размер в мире, который на расстоянии z занимает px пикселей по горизонтали."""
    return px * np.tan(np.radians(camera.fov) / 2) / (window.size[0] / 2) * z

def update_markers(markers, names, rel_c):
    """rel_c - СЖАТЫЕ относительные позиции (N, 3)."""
    for i, name in enumerate(names):
        markers[name].position = to_ursina(rel_c[i])
        markers[name].scale = px_to_world(MARKER_PX, np.linalg.norm(rel_c[i]))
        
def is_occluded(i, rel, radii) -> bool:
    """Закрыто ли тело i (его центр) другим телом, которое ближе к камере.
    rel   - (N, 3) РЕАЛЬНЫЕ относительные позиции, м (сжатие не меняет углы и порядок).
    radii - (N,) радиусы, м.
    """
    d = np.linalg.norm(rel, axis=1)          # расстояния до центров
    dir_i = rel[i] / d[i]                    # единичное направление на i

    for j in range(len(rel)):
        if j == i or d[j] >= d[i]:
            continue
        if d[j] <= radii[j]:
            continue
        alpha_j = np.arcsin(radii[j] / d[j])
        theta = np.arccos(np.clip(np.dot(dir_i, rel[j] / d[j]), -1.0, 1.0))
        if theta < alpha_j:
            return True
    return False

def update_labels(labels, entities, names, rel_c, rel, radii, mass):
    shown = []                                   # экранные позиции уже показанных подписей
    for i in np.argsort(-mass):
        disk = expected_disk_px(radii[i], np.linalg.norm(rel[i]), camera.fov, window.size[0])
        small = disk is not None and disk < LABEL_MAX_PX
        name = names[i]
        if np.dot(ursina_to_phys(camera.forward), rel_c[i]) > 0 and not is_occluded(i, rel, radii) and small:
            pos = entities[name].screen_position
            if any(np.linalg.norm(pos - s) < (25 / window.size[1]) for s in shown): # Порог 25 px
                labels[name].enabled = False
                continue
            labels[name].position = pos + Vec2(0.02, 0.02)
            labels[name].enabled = True
            shown.append(pos)
        else:
            labels[name].enabled = False
