import datetime
import numpy as np

from ursina import *
from panda3d.core import loadPrcFileData
from solarengine.camera.free_camera import FLYING, FREE, ORBIT, TOP, FreeCamera
from solarengine.data.presets import PRESETS, Preset
from solarengine.physics import constants as c
from solarengine.data.horizons import load_date, load_initial_conditions, load_jd, load_codes
from solarengine.data.bodies import MARKER_COLORS, NAMES_RU, masses
from solarengine.physics.simulation import Simulation
from solarengine.render.bodies import RADIUS, create_entities, expected_disk_px, nearest_body, update_entities, update_rotation, ursina_to_phys
from solarengine.render.hud import Hud
from solarengine.render.markers import create_markers, create_labels, is_occluded, update_markers, update_labels
from solarengine.render.sky import create_sky, update_sky
from solarengine.data.stars import BRIGHT_STARS, star_directions
from solarengine.sandbox.aim import Aim
from solarengine.sandbox.spawn import spawn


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
radii = np.array([RADIUS[n] for n in names])
sim = Simulation(names, pos, vel, mass, radii, dt=3600)
entities = create_entities(names)
markers = create_markers(names, [MARKER_COLORS[n] for n in names])
labels = create_labels(names, [NAMES_RU[n] for n in names])
star_names = list(BRIGHT_STARS)
star_dirs = star_directions()
star_markers = create_markers(star_names, ["#FF00FF"] * len(star_names))   # пурпурные - не спутать с планетами
star_labels = create_labels(star_names, star_names)
show_stars = True

i_earth = names.index("Earth")
cam = FreeCamera(np.zeros(3))
cam.last_draw = sim.draw_positions()
D = np.linalg.norm(cam.last_draw[i_earth] - cam.pos) * 2
update_entities(entities, sim.names, sim.draw_positions(), sim.radius, cam.pos, D, D, MIN_NEAR)
jd = jd0 + sim.draw_time() / c.DAY
update_rotation(entities, sim.names, jd)
cam.fly_to(i_earth, sim.radius[i_earth])

aim = Aim()

time_rate = 1 * c.HOUR
preset_n = 0
def current_preset():
    return PRESETS[preset_n % len(PRESETS)]
preset_speed = 1000
preset_name_i = 0
paused = True
last_near = None
merge_info = None
merge_time = 0.0


def update():
    global last_near, paused, merge_info, merge_time
    def name_of(k):
        return sim.names[k] if k is not None else None
    held = {"target": name_of(cam.target), "top": name_of(cam.top_center), "last": name_of(cam.last_target)}

    steps = sim.advance(time.dt, time_rate, budget=0.016) if not paused else 0
    
    for surv, rem, s in sim.merges:
        for d in [entities, markers, labels]:
            destroy(d[rem])
            del d[rem]        
        if rem == "Saturn": destroy(entities["SaturnRing"]); del entities["SaturnRing"]
        for key, name in held.items(): 
            if name == rem: held[key] = surv
            
        merge_info = f"Слияние: {rem} + {surv}"
        merge_time = time.time()
        
    sim.merges.clear()
    cam.target = sim.names.index(held["target"]) if held["target"] else None
    cam.top_center = sim.names.index(held["top"]) if held["top"] else None
    cam.last_target = sim.names.index(held["last"]) if held["last"] else None
    if time.time() - merge_time >= 3:
        merge_info = None
        
    if "Saturn" in sim.names:
        entities["SaturnRing"].scale = RADIUS["Saturn"] / sim.radius[sim.names.index("Saturn")]  # корректировка масштаба кольца при слиянии
    
    draw = sim.draw_positions()
    jd = jd0 + sim.draw_time() / c.DAY
    update_rotation(entities, sim.names, jd)
    cam.pan_locked = aim.active
    cam.update(time.dt, draw, sim.names, sim.radius)
    
    i, d_surface = nearest_body(sim.names, draw, sim.radius, cam.pos)
    rel = draw - cam.pos
    d_center = np.linalg.norm(rel[i])
    d_max = np.linalg.norm(rel, axis=1).max()
    near = max(0.1 * d_surface, MIN_NEAR)
    last_near = near
    unit = near
    D = max(D_MIN, 2 * d_center)
    k = D
    far = 2 * (D + k * np.log(max(d_max, D) / D))
    
    update_sky(sky, far / unit)
    update_markers(star_markers, star_names, star_dirs * 0.5 * far / unit)
    for j, name in enumerate(star_names):
        rel_all = np.vstack([rel, star_dirs[j] * 1e30])
        radii_all = np.hstack([sim.radius, [0]])
        if np.dot(ursina_to_phys(camera.forward), star_dirs[j]) > 0 and not is_occluded(len(rel), rel_all, radii_all) and show_stars:
            star_labels[name].position = star_markers[name].screen_position + Vec2(0.02, 0.02)
            star_markers[name].scale *= 2
            star_labels[name].enabled = True
        else:
            star_labels[name].enabled = False
        
    rel_c, _ = update_entities(entities, sim.names, draw, sim.radius, cam.pos, D, k, unit)
    update_markers(markers, sim.names, rel_c / unit)
    update_labels(labels, entities, sim.names, rel_c, rel, sim.radius)
    
    aim_info = None
    preset = current_preset()
    if cam.mode == TOP:
        i = cam.top_center
        if aim.active:
            aim_info = aim.update(cam, draw, i, c.G * (sim.mass[i] + preset.mass), 2 * sim.radius[cam.top_center])
    elif cam.mode != FREE:
        i = cam.target
    name = sim.names[i]
    dist_center = np.linalg.norm(draw[i] - cam.pos)
    dist_surface = dist_center - sim.radius[i]
    disk = expected_disk_px(sim.radius[i], dist_center, camera.fov, window.size[0])
    body_info = {"name": name, "following": cam.mode != FREE, "dist_surface": dist_surface, "disk_px": disk, "far": far, "near": near,
                 "preset": preset.name, "preset_speed": preset_speed, "aim": aim_info, "merge": merge_info}

    camera.clip_plane_near = near / unit
    camera.clip_plane_far  = far / unit
    hud.update(sim, time_rate, paused, steps, time.dt, body_info)

def input(key):
    global time_rate, paused, show_stars, last_near, preset_n, preset_speed, preset_name_i
    if key == "space" and not aim.active:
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
    elif key == "scroll up" and not aim.active:
        cam.on_scroll(up=True)
    elif key == "scroll down" and not aim.active:
        cam.on_scroll(up=False)
    elif key in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
        i = int(key)
        if i < len(sim.names) and not aim.active:
            radius = sim.radius[i]
            if cam.mode == TOP:
                cam.top_radius = radius
                cam.top_center = i
                cam.top_pan = np.zeros(3)
                cam.top_h = max(cam.top_h, 2 * radius)
            else:
                cam.fly_to(i, radius)
    elif key == "left mouse down" and cam.mode == TOP:
        if not aim.active:
            center = cam.top_center
            aim.was_paused = paused
            paused = True
            aim.start(cam, sim.draw_positions(), center)
    elif key == "left mouse up" and aim.active:
        center = cam.top_center
        preset = current_preset()
        gm = c.G * (sim.mass[center] + preset.mass)
        p_rel, v_rel = aim.finish(cam, sim.draw_positions(), center, gm, 2 * sim.radius[center])
        spawn(sim, entities, markers, labels, preset, f"{preset.name} {preset_name_i}", center, p_rel, v_rel)
        preset_name_i += 1
        paused = aim.was_paused
    elif key == "right mouse down" and aim.active:
        paused = aim.was_paused
        aim.cancel()
    elif key == "f":
        cam.release()
    elif key == "tab":
        if aim.active:
            paused = aim.was_paused
            aim.cancel()
        if cam.mode not in [TOP, FLYING]:
            target = cam.target if cam.target is not None else nearest_body(sim.names, cam.last_draw, sim.radius, cam.pos)[0]
            cam.enter_top(target, sim.draw_positions(), sim.radius[target])
        elif cam.mode == TOP:
            cam.exit_top(sim.draw_positions())
    elif key == "x": # временные решения для быстрых тестов
        cam.fly_to(nearest_body(sim.names, sim.draw_positions(), sim.radius, cam.pos)[0], 2 * last_near)
    elif key == "g":
        if cam.mode != TOP:
            preset = current_preset()
            r_new = preset.radius_m()
            ref = cam.target if cam.target is not None else nearest_body(sim.names, cam.last_draw, sim.radius, cam.pos)[0]
            d0 = max(2*last_near, 10*r_new)
            forward = ursina_to_phys(camera.forward)
            p_rel = (cam.pos - cam.last_draw[ref]) + forward * d0
            v_rel = forward * preset_speed
            spawn(sim, entities, markers, labels, preset, f"{preset.name} {preset_name_i}", ref, p_rel, v_rel)
            preset_name_i += 1
    elif key == "[":
        preset_speed /= 2
    elif key == "]":
        preset_speed *= 2
    elif key == "v":
        preset_n += 1
    elif key == "c":
        cam.fly_to(sim.names.index("Moon"), sim.radius[sim.names.index("Moon")])
    elif key == "n":
        sim.radius[sim.names.index("Saturn")] *= 2.
    elif key == "l":
        # TODO: полный сброс
        pass

app.run()