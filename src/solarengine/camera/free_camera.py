import numpy as np
from ursina import camera, clamp, mouse, held_keys

from solarengine.render.bodies import to_ursina, ursina_to_phys, nearest_body

MIN_D = 1e3  # м, минимальное расстояние до поверхности ближайшего тела, для расчета скорости движения камеры
FREE, FLYING, ORBIT = "free", "flying", "orbit"

class FreeCamera:
    def __init__(self, start_pos):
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
        camera.position = (0, 0, 0)

    def update(self, dt, draw, names):
        self.last_draw = draw
        d_surface = nearest_body(names, draw, self.pos)[1]
        if self.mode == FREE:
            self._rotate_by_mouse()
            self._update_free(dt, d_surface)
        elif self.mode == ORBIT:
            self._rotate_by_mouse()
            self._update_orbit(draw)
        elif self.mode == FLYING:
            self._update_flying(dt, draw)
            
    def _rotate_by_mouse(self):
        if held_keys['right mouse']:
            camera.rotation_x -= mouse.velocity[1] * 100
            camera.rotation_y += mouse.velocity[0] * 100
            
            camera.rotation_x = clamp(camera.rotation_x, -89, 89)
        
    def _update_free(self, dt, d_surface):
        direction = np.zeros(3)
        boost = 10 if held_keys['shift'] else 1
        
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

    def look_at_target(self, rel_ursina):
        camera.lookAt(to_ursina(rel_ursina))
