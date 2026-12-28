import numpy as np
from ursina import Entity, Vec3
from panda3d.core import Mat3, Quat
from solarengine.data.bodies import RADIUS
from solarengine.data.rotation import ROT, body_frame
from solarengine.render.ring_mesh import make_ring
from solarengine.render.sphere_mesh import make_uv_sphere
from solarengine.render.ring_shader import ring_shader
from solarengine.render.sun_lit_shader import sun_lit_shader

TEXTURES = {
    # имя тела -> файл в assets/ (для тех, у кого текстуры нет, - пока color)
    "Sun": "2k_sun.jpg",
    "Earth": "2k_earth_daymap.jpg",
    "Moon": "2k_moon.jpg", # сейчас не используется
    "Mars": "2k_mars.jpg",
    "Jupiter": "2k_jupiter.jpg",
    "Saturn": "2k_saturn.jpg",
    "Venus": "2k_venus_surface.jpg",
    "Mercury": "2k_mercury.jpg",
    "Uranus": "2k_uranus.jpg",
    "Neptune": "2k_neptune.jpg",
    "Pluto": "1k_pluto.jpg" # https://astrogeology.usgs.gov/search/map/pluto_new_horizons_lorri_mvic_global_mosaic_300m + заливка цветом
}

def to_ursina(p):
    """Вектор (x, y, z) физики в метрах -> Vec3 Ursina в условных единицах."""
    return Vec3(p[0], p[2], p[1])

def ursina_to_phys(v):
    """Vec3 Ursina в условных единицах -> вектор (x, y, z) физики в метрах."""
    return np.array([v.x, v.z, v.y])

def frame_to_quat(F) -> Quat:
    """F: (3, 3), строки - "долгота 0", "долгота 90", "полюс" в осях физики.
    Возвращает Quat для setQuat (модель: +x -> долгота 0, +y -> полюс, +z -> 90)."""
    lon0 = to_ursina(F[0])
    lon90 = to_ursina(F[1])
    pole = to_ursina(F[2])
    m = Mat3(lon0.x, lon0.y, lon0.z,
                      pole.x, pole.y, pole.z,
                      lon90.x, lon90.y, lon90.z)
    assert abs(m.determinant() - 1) < 1e-6, f"det = {m.determinant()}"
    q = Quat()
    q.setFromMatrix(m)
    return q

def create_entity(name, radius, texture, emissive=False):
    """Создает Entity для тела с заданным радиусом (м), текстурой и флагом emissive."""
    scale = radius * 2  # диаметр в условных единицах
    entity = Entity(model=make_uv_sphere(), scale=scale, texture=texture)
    if not emissive:
        entity.shader = sun_lit_shader
        entity.set_shader_input('ambient', 0.03)
        entity.set_shader_input('sun_dir', Vec3(1, 0, 0))   # временное значение до первого update
    if emissive:
        entity.set_shader_input('emissive', 1.0)
    return entity

def create_entities(names):
    entities = {}
    for name in names:
        radius = RADIUS[name]
        texture = TEXTURES.get(name, None)
        emissive = name == "Sun"
        entity = create_entity(name, radius, texture, emissive)
        entities[name] = entity
        
    saturn = entities["Saturn"]
    r0, r1 = 70_690e3, 140_760e3   # https://nssdc.gsfc.nasa.gov/planetary/factsheet/satringfact.html + Калибровка
    k = 2 * RADIUS["Saturn"]
    saturn_ring = Entity(parent=saturn, model=make_ring(r0 / k, r1 / k), scale=1.0, texture="2k_saturn_ring_alpha.png", double_sided=True)
    saturn_ring.shader = ring_shader # sun_dir и ambient наследуются от Сатурна (Panda3D)
    entities["SaturnRing"] = saturn_ring
    return entities

def nearest_body(pos, radii, cam_pos) -> tuple[int, float]:
    """Расстояние от камеры до поверхности ближайшего тела, м."""
    rel = pos - cam_pos
    dist = np.linalg.norm(rel, axis=1)
    i = np.argmin(dist - radii)
    return i, (dist - radii)[i]

def expected_disk_px(radius, distance, fov_deg, width_px) -> float:
    """Ожидаемый индекс, диаметр диска шара на экране, px. distance - до ЦЕНТРА."""
    if distance <= radius:
        return None
    fov_rad = np.radians(fov_deg)
    alpha = np.arcsin(radius / distance)
    return width_px * np.tan(alpha) / np.tan(fov_rad / 2)

def compress(rel, D, k):
    """rel: (N, 3) относительные позиции, м. Возвращает (rel_сжатые, s) - s: (N,) коэффициенты.
    d <= D: без изменений (s = 1); d > D: d' = D + k*ln(d/D), s = d'/d."""
    d = np.linalg.norm(rel, axis=1)
    s = np.where(d <= D, 1, (D + k * np.log(np.maximum(d, D) / D)) / d)
    rel_c = rel * s[:, np.newaxis]
    return rel_c, s

def update_entities(entities, names, pos, radius, cam_pos, D, k, unit):
    rel = pos - cam_pos
    rel_c, s = compress(rel, D, k)
    i_sun = names.index("Sun")
    for i, name in enumerate(names):
        entities[name].position = to_ursina(rel_c[i]/ unit) 
        entities[name].scale = 2 * radius[i] * s[i] / unit
        if i == i_sun:
            continue
        v = pos[i_sun] - pos[i]
        v = v / np.linalg.norm(v)
        entities[name].set_shader_input('sun_dir', to_ursina(v))
    return rel_c, s

def update_rotation(entities, names, jd):
    for name in names:
        if name not in ROT:
            continue
        entities[name].setQuat(frame_to_quat(body_frame(name, jd)))