import numpy as np
from ursina import camera, clamp, mouse, held_keys, Vec3, lerp_angle, lerp

from solarengine.render.bodies import to_ursina, ursina_to_phys, nearest_body

MIN_D = 1e3  # м, минимальное расстояние до поверхности ближайшего тела, для расчета скорости движения камеры
FREE, FLYING, ORBIT, TOP, MORPH = "free", "flying", "orbit", "top", "morph"

class FreeCamera:
    def __init__(self, start_pos=np.zeros(3)):
        self.pos = np.array(start_pos, dtype=np.float64)
        self.target = None
        self.offset = np.zeros(3)
        self.k = 1.0  # коэффициент скорости движения камеры, умножается на расстояние до поверхности ближайшего тела
        self.tau = 0.1  # время сглаживания скорости камеры, с
        self.vel = np.zeros(3)
        self.mode = FREE
        self.radius = None
        self.fly_time = 2.0 # время полета к цели, с
        self.last_draw = None
        self.pan_locked = False
        self.top_center = None
        self.last_target = None
        self.last_center = None
        self.morph_duration = 1.5
        camera.position = (0, 0, 0)

    def update(self, dt, draw, radius):
        self.last_draw = draw
        d_surface = nearest_body(draw, radius, self.pos)[1]
        if self.mode == FREE:
            self._rotate_by_mouse()
            self._update_free(dt, d_surface)
        elif self.mode == ORBIT:
            self._rotate_by_mouse()
            self._update_orbit(draw)
        elif self.mode == FLYING:
            self._update_flying(dt, draw)
        elif self.mode == TOP:
            self._update_top(dt, draw, radius)
        elif self.mode == MORPH: 
            self._update_morph(dt, draw)
            
    def _rotate_by_mouse(self):
        if held_keys['right mouse']:
            camera.rotation_x -= mouse.velocity[1] * 100
            camera.rotation_y += mouse.velocity[0] * 100
            
            camera.rotation_x = clamp(camera.rotation_x, -89, 89)
        
    def _update_free(self, dt, d_surface):
        direction = np.zeros(3)
        boost = 5 if held_keys['shift'] else 1
        
        if held_keys['w']:
            direction += ursina_to_phys(camera.forward)
        if held_keys['s']:
            direction -= ursina_to_phys(camera.forward)
        if held_keys['a']:
            direction -= ursina_to_phys(camera.right)
        if held_keys['d']:
            direction += ursina_to_phys(camera.right)
        if held_keys['q']:
            direction += ursina_to_phys(camera.up)
        if held_keys['e']:
            direction -= ursina_to_phys(camera.up)
            
        direction = direction / np.linalg.norm(direction) if np.linalg.norm(direction) > 0 else direction
        
        d = max(d_surface, MIN_D)
        mod = self.k * boost * d
        v_target = direction * mod
        self.vel += (v_target - self.vel) * (1 - np.exp(-dt/self.tau))
        step = np.linalg.norm(self.vel) * dt
        if step > 0.5 * d:
            self.vel *= (0.5 * d) / step
            
        self.pos += self.vel * dt
        
    def smoothstep(self, x):
        """Сглаживание 0..1: 3x^2 - 2x^3."""
        return x * x * (3 - 2 * x)

    def _update_flying(self, dt, draw):
        self.t_fly += dt
        s = min(self.t_fly / self.fly_time, 1)               
        e = self.smoothstep(s)
        log_d = np.log(self.d0) * (1 - e) + np.log(self.d1) * e
        d = np.exp(log_d)
        self.pos = draw[self.target] + self.fly_dir * d
        r = self.smoothstep(min(s / 0.3, 1))
        f = self.slerp_dir(self.f0, self.f1, r, self.u0)
        self.look_at_target(f)
        if s >= 1:
            self.offset = self.fly_dir * self.d1
            self.mode = ORBIT
    
    def _update_orbit(self, draw):
        dist = np.linalg.norm(self.offset)
        self.offset = -ursina_to_phys(camera.forward) * dist
        self.pos = draw[self.target] + self.offset
        
        
    def enter_top(self, center, draw, radius_center):
        self.last_mode = self.mode
        self.last_target = self.target
        self.last_offset = self.offset.copy()
        self.last_rotation = camera.rotation
        self.last_pos_rel = self.pos - draw[center]
        
        if center != self.top_center:        # другое тело -> по умолчанию
            self.top_pan = np.zeros(3)
            self.top_h = max(np.linalg.norm(self.last_pos_rel), 3 * radius_center)
            self.top_h = max(self.top_h, 2 * radius_center)     # тело могло вырасти при слиянии
        self.top_center = center             # ПОСЛЕ проверки
        self.last_center = center
        self.top_radius = radius_center
        self._start_morph(self.top_pan + np.array([0, 0, self.top_h]), (90, 0, 0), TOP, draw)

    def exit_top(self, draw):
        self.target = self.last_target
        self.offset = self.last_offset
        self.top_center = self.last_center
        self._start_morph(self.last_pos_rel, self.last_rotation, self.last_mode, draw)
        self.vel = np.zeros(3)

    def _update_top(self, dt, draw, radius):
        camera.rotation = (90, 0, 0)
        direction = np.zeros(3)
        if held_keys['w'] and not self.pan_locked:
            direction += ursina_to_phys(camera.up)
        if held_keys['s'] and not self.pan_locked:
            direction -= ursina_to_phys(camera.up)
        if held_keys['a'] and not self.pan_locked:
            direction -= ursina_to_phys(camera.right)
        if held_keys['d'] and not self.pan_locked:
            direction += ursina_to_phys(camera.right)
        direction = direction / np.linalg.norm(direction) if np.linalg.norm(direction) > 0 else direction
        self.top_pan += direction * self.k * self.top_h * dt
        self.pos = draw[self.top_center] + self.top_pan + np.array([0, 0, self.top_h])
        i, dist = nearest_body(draw, radius, self.pos)
        if dist + radius[i] < 2 * radius[i]:
            self.top_h = max(self.top_h, 2 * radius[i])
            self.pos = draw[self.top_center] + self.top_pan + np.array([0, 0, self.top_h])
        
    def _axes(self):
        """(3, 3): строки - right, up, forward камеры в осях физики."""
        return np.array([ursina_to_phys(camera.right), ursina_to_phys(camera.up), ursina_to_phys(camera.forward)])

    def _start_morph(self, rel1, rot1, next_mode, draw):
        """rel1 - где камера окажется относительно top_center, rot1 - её поворот там."""
        c0 = self._axes() @ (draw[self.top_center] - self.pos)  # где тело для глаза сейчас
        self.m_rot0 = Vec3(camera.rotation)
        camera.rotation = rot1                # на миг встать в конец
        c1 = self._axes() @ (-rel1)  # где тело будет в конце
        
        camera.rotation = self.m_rot0         # вернуть: кадр ещё не рисовался
        self.m_d0, self.m_d1 = np.linalg.norm(c0), np.linalg.norm(c1)
        self.m_s0, self.m_s1 = c0 / self.m_d0, c1 / self.m_d1
        self.m_rot1 = Vec3(rot1)
        self.m_next = next_mode
        self.morph_time = 0.0
        self.mode = MORPH

    def _update_morph(self, dt, draw):
        self.morph_time += dt
        s = min(self.morph_time / self.morph_duration, 1)               
        e = self.smoothstep(s)
        pitch = lerp(self.m_rot0.x, self.m_rot1.x, e)
        yaw = lerp_angle(self.m_rot0.y, self.m_rot1.y, e)
        roll = 0
        log_d = np.log(self.m_d0) * (1 - e) + np.log(self.m_d1) * e
        d = np.exp(log_d)
        u = self.slerp_dir(self.m_s0, self.m_s1, e, np.array([0., 1., 0.]))
        camera.rotation = Vec3(pitch, yaw, roll)
        self.pos = draw[self.top_center] - (u * d) @ self._axes()
        if s >= 1:
            camera.rotation = self.m_rot1
            self.mode = self.m_next
        
    # ---------- цели по именам (индексы съезжают при слиянии) ----------
    def targets_by_name(self, names):
        """Имена тел, на которые смотрит камера. Вызывать ДО шага физики."""
        held = {}
        for field in ("target", "top_center", "last_target", "last_center"):
            i = getattr(self, field)
            held[field] = names[i] if i is not None else None
        return held

    def restore_targets(self, names, held, replaced):
        """Найти индексы заново. replaced: [(выживший, поглощённый), ...] по порядку слияний."""
        for field, name in held.items():
            for surv, rem in replaced:
                if name == rem:
                    name = surv
            setattr(self, field, names.index(name) if name is not None else None)
            
    def forget(self, name, names, held):
        """Если удалили тело, на которое смотрела камера, сбросить цель."""
        for field, f_name in held.items():
            if f_name == name or f_name == None:
                setattr(self, field, None)
            else:
                setattr(self, field, names.index(f_name))

    def keep_outside(self, radius):
        """После слияния цель могла смениться или вырасти: не остаться внутри неё."""
        self.radius = radius
        dist = np.linalg.norm(self.offset)
        if dist < radius:
            self.offset *= 3 * radius / dist

    # ---------- команды ----------
    def fly_to(self, i, radius):
        pos_target = self.last_draw[i]
        rel = self.pos - pos_target
        self.d0 = max(np.linalg.norm(rel), 1.0)
        self.d1 = 3 * radius
        self.fly_dir = rel / self.d0 if self.d0 > 0 else np.array([0, 0, 1], dtype=np.float64)
        self.target = i
        self.t_fly = 0
        self.mode = FLYING
        self.f0 = ursina_to_phys(camera.forward)
        self.u0 = ursina_to_phys(camera.up)
        self.f1 = -self.fly_dir
        self.radius = radius
        
    def top_select(self, i, radius):
        """Сверху выбрали тело i: новый центр и новый обратный адрес."""
        self.top_center = i
        self.top_radius = radius
        self.top_pan = np.zeros(3)
        self.top_h = max(self.top_h, 2 * radius)
        if i != self.last_center:
            now = Vec3(camera.rotation)
            camera.rotation = self.last_rotation     # на миг встать, как в _start_morph
            self.last_offset = -ursina_to_phys(camera.forward) * 3 * radius
            camera.rotation = now
            self.last_pos_rel = self.last_offset.copy()
            self.target = i
            self.last_target = i
            self.last_center = i
            self.last_mode = ORBIT
            self.radius = radius
        self._start_morph(np.array([0, 0, self.top_h]), (90, 0, 0), TOP, self.last_draw)
        
    def slerp_dir(self, a, b, t, up):
        """Поворот единичного вектора a к единичному b на долю t угла между ними
        (по дуге большого круга, постоянная угловая скорость).
        up - запасная ось (перпендикулярна a), если a и b почти противоположны."""
        theta = np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))
        if theta < 1e-6:
            return b
        n = np.cross(a, b)
        if np.linalg.norm(n) < 1e-6:
            n = up
        n = n / np.linalg.norm(n)
        phi = t * theta
        return np.cross(n, a) * np.sin(phi) + a * np.cos(phi)
    
    def release(self):
        self.mode = FREE
        self.target = None
        self.vel = np.zeros(3)
        self.radius = None

    def on_scroll(self, up: bool):
        if self.mode == FREE:
            self.k *= 1.1 if up else 1/1.1
        elif self.mode == ORBIT:
            self.offset *= 1/1.1 if up else 1.1
            dist = max(np.linalg.norm(self.offset), self.radius * 1.01)
            self.offset = self.offset / np.linalg.norm(self.offset) * dist
        elif self.mode == TOP:
            self.top_h *= 1/1.1 if up else 1.1
            self.top_h = max(self.top_h, self.top_radius * 2)

    def look_at_target(self, rel_ursina):
        camera.lookAt(to_ursina(rel_ursina))
