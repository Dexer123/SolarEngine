import datetime
import numpy as np

from ursina import *
from panda3d.core import loadPrcFileData
from solarengine.camera.free_camera import FREE, ORBIT, FreeCamera
from solarengine.physics import constants as c
from solarengine.data.horizons import load_date, load_initial_conditions, load_jd, load_codes
from solarengine.data.bodies import MARKER_COLORS, NAMES_RU, masses
from solarengine.physics.simulation import Simulation
from solarengine.render.bodies import RADIUS, create_entities, expected_disk_px, nearest_body, update_entities, update_rotation, ursina_to_phys
from solarengine.render.hud import Hud
from solarengine.render.markers import create_markers, create_labels, is_occluded, update_markers, update_labels
from solarengine.render.sky import create_sky, update_sky
from solarengine.data.stars import BRIGHT_STARS, star_directions


MIN_NEAR = 1e3  # м, минимальное значение camera.clip_plane_near
D_MIN = 1e3

loadPrcFileData('', 'view-frustum-cull 0')
app = Ursina()
Texture.default_filtering = 'mipmap'
sky = create_sky()

data_path = "data/solar_system_moon_2026-11-21.json"
names, pos, vel = load_initial_conditions(data_path)
jd0 = load_jd(data_path)
date = datetime.datetime.strptime(load_date(data_path), "%Y-%m-%d")
hud = Hud(date, jd0)
codes = load_codes(data_path)
mass = masses([codes[n] for n in names])
sim = Simulation(names, pos, vel, mass, dt=3600)
entities = create_entities(names)
markers = create_markers(names, [MARKER_COLORS[n] for n in names])
labels = create_labels(names, [NAMES_RU[n] for n in names])
star_names = list(BRIGHT_STARS)
star_dirs = star_directions()
star_markers = create_markers(star_names, ["#FF00FF"] * len(star_names))   # пурпурные - не спутать с планетами
star_labels = create_labels(star_names, star_names)
show_stars = True
radii = np.array([RADIUS[n] for n in names])

i_earth = names.index("Earth")
cam = FreeCamera(np.zeros(3))
cam.last_draw = sim.draw_positions()
D = np.linalg.norm(cam.last_draw[i_earth] - cam.pos) * 2
update_entities(entities, sim.names, sim.draw_positions(), cam.pos, D, D, MIN_NEAR)
jd = jd0 + sim.draw_time() / c.DAY
update_rotation(entities, sim.names, jd)
cam.fly_to(i_earth, RADIUS["Earth"])

time_rate = 1 * c.HOUR
paused = True


def update():
    steps = sim.advance(time.dt, time_rate, budget=0.016) if not paused else 0
    draw = sim.draw_positions()
    jd = jd0 + sim.draw_time() / c.DAY
    update_rotation(entities, sim.names, jd)
    cam.update(time.dt, draw, sim.names)
    
    i, d_surface = nearest_body(sim.names, draw, cam.pos)
    rel = draw - cam.pos
    d_center = np.linalg.norm(rel[i])
    d_max = np.linalg.norm(rel, axis=1).max()
    near = max(0.1 * d_surface, MIN_NEAR)
    unit = near
    D = max(D_MIN, 2 * d_center)
    k = D
    far = 2 * (D + k * np.log(max(d_max, D) / D))
    
    update_sky(sky, far / unit)
    update_markers(star_markers, star_names, star_dirs * 0.5 * far / unit)
    for i, name in enumerate(star_names):
        rel_all = np.vstack([rel, star_dirs[i] * 1e30])
        radii_all = np.hstack([radii, [0]])
        if np.dot(ursina_to_phys(camera.forward), star_dirs[i]) > 0 and not is_occluded(len(rel), rel_all, radii_all) and show_stars:
            star_labels[name].position = star_markers[name].screen_position + Vec2(0.02, 0.02)
            star_markers[name].scale *= 2
            star_labels[name].enabled = True
        else:
            star_labels[name].enabled = False
        
    rel_c, _ = update_entities(entities, sim.names, draw, cam.pos, D, k, unit)
    update_markers(markers, sim.names, rel_c / unit)
    update_labels(labels, entities, sim.names, rel_c, rel, radii)
    
    i = cam.target if cam.mode != FREE else i
    name = sim.names[i]
    dist_center = np.linalg.norm(draw[i] - cam.pos)
    dist_surface = dist_center - RADIUS[name]
    disk = expected_disk_px(RADIUS[name], dist_center, camera.fov, window.size[0])
    body_info = {"name": name, "following": cam.mode != FREE, "dist_surface": dist_surface, "disk_px": disk, "far": far, "near": near}

    camera.clip_plane_near = near / unit
    camera.clip_plane_far  = far / unit
    hud.update(sim, time_rate, paused, steps, time.dt, body_info)

def input(key):
    global time_rate, paused, show_stars
    if key == "space":
        paused = not paused
    elif key == "+":
        time_rate *= 2
    elif key == "-":
        time_rate /= 2
    elif key == "z":
        camera.fov = 10 if camera.fov == 40 else 40
    elif key == "b":
        for name in star_names:
            star_markers[name].enabled = not star_markers[name].enabled
            show_stars  = not show_stars 
    elif key == "r":
        time_rate = -time_rate
    elif key == "scroll up":
        cam.on_scroll(up=True)
    elif key == "scroll down":
        cam.on_scroll(up=False)
    elif key in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
        i = int(key)
        if i < len(sim.names):
            radius = RADIUS[sim.names[i]]
            cam.fly_to(i, radius)
    elif key == "x": # временное решение для быстрого взгляда на Солнце
        camera.lookAt(entities["Sun"])
    elif key == "v":
        camera.lookAt(star_markers["Sirius"])
    elif key == "f":
        cam.release()

app.run()