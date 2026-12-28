import numpy as np
from panda3d.core import loadPrcFileData
from ursina import Ursina, Texture, camera, window, time

from solarengine.camera.free_camera import FLYING, FREE, ORBIT, TOP, MORPH, FreeCamera
from solarengine.physics import constants as c
from solarengine.render.bodies import expected_disk_px, ursina_to_phys
from solarengine.render.hud import Hud
from solarengine.render.sky import create_sky, update_sky
from solarengine.render.stars import StarOverlay
from solarengine.render.view import compute_view
from solarengine.sandbox.aim import Aim
from solarengine.sandbox.spawn import spawn
from solarengine.sandbox.world import World
from solarengine.ui_state import UiState

DATA_PATH = "data/solar_system_moon_2026-11-21.json"


# ---------- мир ----------
def new_world():
    global world, cam, ui, view
    world = World(DATA_PATH)
    cam = FreeCamera()
    cam.last_draw = world.sim.draw_positions()
    i = world.sim.names.index("Earth")
    cam.fly_to(i, world.sim.radius[i])
    ui = UiState()
    view = compute_view(cam.last_draw, world.sim.radius, cam.pos)

def reset():
    aim.cancel()
    world.destroy()
    hud.reset()
    new_world()


# ---------- запуск (один раз) ----------
loadPrcFileData('', 'view-frustum-cull 0')
app = Ursina()
window.fps_counter.enabled = False
window.entity_counter.enabled = False
window.collider_counter.enabled = False
window.exit_button.visible = False
Texture.default_filtering = 'mipmap'
sky = create_sky()
new_world()
hud = Hud(world.date, world.jd0)
aim = Aim()
stars = StarOverlay()


# ---------- кадр ----------
def step_physics():
    """Время + слияния + перенацеливание камеры. Возвращает число шагов."""
    sim = world.sim
    held = cam.targets_by_name(sim.names)      # ДО advance: после слияния индексы съедут
    steps = 0 if ui.paused else sim.advance(time.dt, ui.time_rate, budget=0.016)
    replaced = world.apply_merges()
    cam.restore_targets(sim.names, held, replaced)
    if replaced and cam.target is not None:
        cam.keep_outside(sim.radius[cam.target])

    for surv, rem in replaced:
        ui.message = f"Слияние: {rem} + {surv}"
        ui.message_time = time.time()
    if time.time() - ui.message_time >= 3:
        ui.message = None
    return steps

def focus_body():
    """О каком теле речь: центр вида сверху / цель камеры / ближайшее."""
    if cam.mode in (TOP, MORPH):  return cam.top_center
    if cam.mode != FREE: return cam.target
    return view.nearest

def trail_center():
    """Индекс тела-отсчёта для следов или None."""
    if ui.trail_mode == 0:
        return None
    elif ui.trail_mode == 1:
        return world.sim.names.index("Sun")
    elif ui.trail_mode == 2:
        return cam.top_center if cam.mode in (TOP, MORPH) else cam.target if cam.target is not None else world.sim.names.index("Sun")

def update_aim(draw):
    """Стрелка и числа прицеливания; None, если не целимся."""
    if not aim.active:
        return None
    sim, i = world.sim, cam.top_center
    gm = c.G * (sim.mass[i] + ui.preset.mass)
    return aim.update(cam, draw, i, gm, 2 * sim.radius[i])

def hud_info(draw, aim_info):
    """Словарь для HUD."""
    sim, i = world.sim, focus_body()
    dist_center = np.linalg.norm(draw[i] - cam.pos)
    return {
        "name": sim.names[i],
        "mode": cam.mode,
        "following": cam.mode != FREE,
        "dist_surface": dist_center - sim.radius[i],
        "disk_px": expected_disk_px(sim.radius[i], dist_center, camera.fov, window.size[0]),
        "far": view.far,
        "near": view.near,
        "preset": ui.preset.name,
        "preset_speed": ui.preset_speed,
        "aim": aim_info,
        "message": ui.message,
    }

def update():
    global view
    steps = step_physics()
    sim = world.sim
    draw = sim.draw_positions()

    cam.pan_locked = aim.active
    cam.update(time.dt, draw, sim.radius)

    view = compute_view(draw, sim.radius, cam.pos)
    camera.clip_plane_near = view.near / view.unit
    camera.clip_plane_far = view.far / view.unit

    update_sky(sky, view.far / view.unit)
    stars.update(view, draw - cam.pos, sim.radius)
    world.update_visuals(draw, cam.pos, view)
    trails = world.trails
    trails.sync(sim.names, world.markers)
    if not ui.paused:
        trails.record(time.dt, draw)
    trails.draw(draw, cam.pos, view, trail_center())

    aim_info = update_aim(draw)
    hud.update(sim, ui.time_rate, ui.paused, steps, time.dt, hud_info(draw, aim_info))


# ---------- действия ----------
def launch(ref, p_rel, v_rel):
    """Запустить тело текущего пресета относительно тела ref."""
    preset = ui.preset
    spawn(world.sim, world.entities, world.markers, world.labels,
          preset, f"{preset.name} {ui.preset_name_i}", ref, p_rel, v_rel)
    ui.preset_name_i += 1

def throw_forward():
    """Бросок от лица камеры (g), только в 3D."""
    if cam.mode == TOP:
        return
    ref = focus_body()
    forward = ursina_to_phys(camera.forward)
    d0 = max(2 * view.near, 10 * ui.preset.radius_m())
    p_rel = (cam.pos - cam.last_draw[ref]) + forward * d0
    launch(ref, p_rel, forward * ui.preset_speed)

def start_aim():
    aim.was_paused = ui.paused
    ui.paused = True
    aim.start(cam, world.sim.draw_positions(), cam.top_center, world.sim.mass)

def finish_aim():
    p_rel, v_rel = aim.finish(world.sim.draw_positions(), cam.top_center)
    launch(cam.top_center, p_rel, v_rel)
    ui.paused = aim.was_paused

def cancel_aim():
    aim.cancel()
    ui.paused = aim.was_paused

def toggle_top_view():
    sim = world.sim
    if cam.mode == TOP:
        cam.exit_top(sim.draw_positions())
    elif cam.mode != FLYING:
        i = focus_body()
        cam.enter_top(i, sim.draw_positions(), sim.radius[i])
    

def select_body(i):
    """Цифры: в 3D перелёт, сверху новый центр вида."""
    sim = world.sim
    if i >= len(sim.names):
        return
    radius = sim.radius[i]
    if cam.mode == TOP:
        cam.top_select(i, radius)
    else:
        cam.fly_to(i, radius)


# ---------- клавиши ----------
def time_keys(key):
    if key == "space": ui.paused = not ui.paused
    elif key == "h":   hud.text.enabled = not hud.text.enabled
    elif key == "+":   ui.time_rate *= 2
    elif key == "-":   ui.time_rate /= 2
    elif key == "r":   ui.time_rate = -ui.time_rate

def camera_keys(key):
    if key == "scroll up":     cam.on_scroll(up=True)
    elif key == "scroll down": cam.on_scroll(up=False)
    elif key == "z":           camera.fov = 10 if camera.fov == 40 else 40
    elif key == "f":           cam.release()
    elif key == "tab":         toggle_top_view()
    elif key == "b":           stars.toggle()
    elif key == "t":           ui.trail_mode = (ui.trail_mode + 1) % 3
    elif key.isdigit():        select_body(int(key))
    elif key == "x":           cam.fly_to(view.nearest, world.sim.radius[view.nearest])

def sandbox_keys(key):
    if key == "left mouse down" and cam.mode == TOP: start_aim()
    elif key == "g": throw_forward()
    elif key == "[": ui.preset_speed /= 2
    elif key == "]": ui.preset_speed *= 2
    elif key == "v": ui.preset_n += 1
    elif key == "p": 
        i = focus_body()
        name = world.sim.names[i]
        if name != "Sun":
            body_pos = world.sim.draw_positions()[i]
            sun_pos = world.sim.draw_positions()[world.sim.names.index("Sun")]
            held = cam.targets_by_name(world.sim.names)
            world.sim.remove_body(i)
            world.remove_visuals(name)
            cam.forget(name, world.sim.names, held)
            if cam.mode in (ORBIT, FLYING):
                cam.target = None
                cam.release()
            elif cam.mode in (TOP, MORPH):
                cam.last_pos_rel += body_pos - sun_pos
                cam.top_pan += body_pos - sun_pos
                cam.top_radius = world.sim.radius[world.sim.names.index("Sun")]
                cam.last_center = world.sim.names.index("Sun")
                cam.top_center = world.sim.names.index("Sun")
                if cam.last_target is None and cam.last_mode in (ORBIT, FLYING):
                    cam.last_mode = FREE
        else:
            ui.message = "Нельзя удалить Солнце!"
            ui.message_time = time.time()

                    
def aim_keys(key):
    """Пока целимся, работают только эти клавиши."""
    if key == "left mouse up":      finish_aim()
    elif key == "right mouse down": cancel_aim()
    elif key == "v":                ui.preset_n += 1
    elif key == "tab":
        cancel_aim()
        toggle_top_view()

def debug_keys(key):
    """Временные клавиши для тестов."""
    sim = world.sim
    if key == "c":   select_body(sim.names.index("Moon"))

def input(key):
    if key == "l":
        reset()
    elif aim.active:
        aim_keys(key)
    elif cam.mode == MORPH:
        time_keys(key)      # во время перехода - только время
    else:
        time_keys(key)
        camera_keys(key)
        sandbox_keys(key)
        debug_keys(key)


app.run()