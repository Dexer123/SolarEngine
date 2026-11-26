import numpy as np
from ursina import Entity
from ursina.shaders import unlit_shader
from solarengine.render.sphere_mesh import make_uv_sphere
from solarengine.data.rotation import galactic_frame
from solarengine.render.bodies import frame_to_quat

def create_sky(texture="8k_stars.jpg", flip_u=False, mirror_tex=False):
    """Сфера неба: центр в камере (0,0,0), вид изнутри, фон, без освещения."""
    sky = Entity(model=make_uv_sphere(flip_u=flip_u, mirror_tex=mirror_tex), texture=texture, shader=unlit_shader, double_sided=True)
    sky.setBin('background', 0)
    sky.setDepthWrite(False)
    F = galactic_frame()
    F = np.array([F[0], -F[1], -F[2]])  # текстура нарисована вверх ногами, юг Галактики сверху; подобрано перебором по 5 ярким звёздам
    sky.setQuat(frame_to_quat(F))
    return sky

def update_sky(sky, far):
    """Каждый кадр: радиус неба = 0.8*far (у модели радиус 0.5)."""
    sky.scale = far * 0.8