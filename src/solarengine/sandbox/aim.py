import numpy as np
from ursina import Vec3, camera, mouse, held_keys, window, Entity, Mesh
from solarengine.render.bodies import to_ursina, ursina_to_phys

class Aim:
    """Прицеливание в виде сверху: нажал -> тянешь -> отпустил."""
    def __init__(self):
        self.active = False
        self.p0 = None          # точка старта, физика (м)
        self.screen0 = None     # та же точка на экране (mouse.position при нажатии)
        self.was_paused = None
        self.arrow = None       # Entity с линией в camera.ui

    def _k(self):
        """Возвращает коэффициент k для перевода смещения мыши в delta (оси физики, м) на плоскости z = draw[center][2]."""
        aspect = window.aspect_ratio
        fov_rad = np.radians(camera.fov)
        return 2 * np.tan(fov_rad / 2) / aspect

    def pick_plane(self, cam, z_plane) -> np.ndarray:
        """Точка под курсором на плоскости z = z_plane (оси физики, м)."""
        f, r, u = ursina_to_phys(camera.forward), ursina_to_phys(camera.right), ursina_to_phys(camera.up)
        
        d = f + self._k() * (mouse.x * r + mouse.y * u)
        t = (z_plane - cam.pos[2]) / d[2]
        return cam.pos + t * d

    def start(self, cam, draw, center):
        self.p0 = self.pick_plane(cam, draw[center][2])
        self.screen0 = mouse.position
        self.active = True
        self.v_rel = np.zeros(3)
        if self.arrow is None:
            self.arrow = Entity(parent=camera.ui, model=Mesh(vertices=[(0, 0, 0), (0, 0, 0)], mode='line', thickness=3))
        self.arrow.enabled = True
        
    def update(self, cam, draw, center, gm, r_min):
        self.p1 = self.pick_plane(cam, draw[center][2])
        delta = self.p1 - self.p0
        r = np.linalg.norm(self.p0 - draw[center])
        r = max(r, r_min)
        omega = np.sqrt(gm / r**3) if r > 0 else 0
        delta = self._snap(delta, self.p0 - draw[center], r)
        self.v_rel = delta * omega

        if self.arrow is not None:
            H = cam.pos[2] - draw[center][2]
            end = self.screen0 + Vec3(delta[0], delta[1], 0) / (H * self._k())
            self.arrow.model.vertices = [self.screen0, end]
            self.arrow.model.generate()

        return np.linalg.norm(delta) * omega, np.sqrt(gm/r), np.sqrt(2*gm/r) 
            
    def finish(self, cam, draw, center, gm, r_min) -> tuple[np.ndarray, np.ndarray]:
        p_rel = self.p0 - draw[center]
        v_rel = self.v_rel
        self.active = False
        if self.arrow is not None:
            self.arrow.enabled = False
        return p_rel, v_rel
        
    def cancel(self):       # ПКМ
        self.active = False
        self.p0 = None
        self.screen0 = None
        if self.arrow is not None:
            self.arrow.enabled = False
            
    def _snap(self, delta, p_rel, r):
        """Ctrl - круговая, Shift - по касательной, иначе как есть. Возвращает новый delta."""
        if held_keys['control']:
            t_hat = np.cross([0, 0, 1], p_rel)
            if np.linalg.norm(t_hat) == 0: return delta
            t_hat = t_hat / np.linalg.norm(t_hat)
            return r * t_hat
        elif held_keys['shift']:
            t_hat = np.cross([0, 0, 1], p_rel)
            if np.linalg.norm(t_hat) == 0: return delta
            t_hat = t_hat / np.linalg.norm(t_hat)
            return np.dot(delta, t_hat) * t_hat
        else:
            return delta