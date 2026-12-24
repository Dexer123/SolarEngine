import numpy as np
from ursina import Entity, Mesh, destroy
from ursina.shaders import unlit_shader
from solarengine.render.bodies import compress

M = 600              # снимков в хвосте
SAMPLE_DT = 1 / 30   # с РЕАЛЬНОГО времени между снимками

class Trails:
    def __init__(self):
        self.names = []                          # имена столбцов buf
        self.buf = np.full((M, 0, 3), np.nan)    # (снимок, тело, xyz), м, от старых к новым
        self.lines = {}                          # имя -> Entity
        self.timer = 0.0

    def sync(self, names, markers):
        """Подогнать столбцы и линии под текущий список тел (спавн, слияние, удаление)."""
        if names == self.names:
            return
        ghosts = [n for j, n in enumerate(self.names)
          if n not in names and not np.all(np.isnan(self.buf[:, j, :]))]
        cols = list(names) + ghosts
        if cols == self.names:
            return
        new = np.full((M, len(cols), 3), np.nan)

        for i, name in enumerate(cols):
            if name in self.names:
                j = self.names.index(name)
                new[:, i, :] = self.buf[:, j, :]
            else:
                self.lines[name] = self._make_line(markers[name].color)
        for name in list(self.lines):
            if name not in cols:
                destroy(self.lines[name])
                del self.lines[name]
        self.buf = new
        self.names = cols

    def record(self, real_dt, pos_now):
        """Раз в SAMPLE_DT: сдвинуть буфер, последним записать pos_now (N, 3)."""
        self.timer += real_dt
        if self.timer >= SAMPLE_DT:
            self.timer = 0.0
            self.buf = np.roll(self.buf, -1, axis=0)
            self.buf[-1] = np.nan
            self.buf[-1, :len(pos_now)] = pos_now

    def draw(self, pos_now, cam_pos, view, center):
        """center - индекс тела-отсчёта; None - следы выключены."""
        if center is None:
            for line in self.lines.values():
                line.enabled = False
            return
        pos = np.full((len(self.names), 3), np.nan)
        pos[:len(pos_now)] = pos_now
        pts = self.buf - self.buf[:, center, np.newaxis, :]
        pts = np.concatenate((pts, pos[np.newaxis, :, :] - pos[center, np.newaxis, :]), axis=0)
        pts = pts - cam_pos[np.newaxis, np.newaxis, :] + pos[center]
        pts, _ = compress(pts.reshape(-1, 3), view.D, view.k)
        pts = pts.reshape(-1, len(self.names), 3) / view.unit
        pts = pts[:, :, [0, 2, 1]].astype(np.float32)
        for i, name in enumerate(self.names):
            self._set_line(name, pts[:, i, :])
            if i == center:
                self.lines[name].enabled = False

    def _make_line(self, color):
        line = Entity(model=Mesh(vertices=[], mode='line', thickness=2, static=False),
                      shader=unlit_shader, color=color)
        line.setDepthWrite(False)
        return line

    def _set_line(self, name, pts):
        alive = ~np.isnan(pts).any(axis=1)      # маска ДО отсева
        alpha = np.linspace(0, 1, len(pts))[alive]
        pts = pts[alive]
        if len(pts) < 2:
            self.lines[name].enabled = False
            return
        colors = np.ones((len(pts), 4), dtype=np.float32)
        colors[:, 3] = alpha
        
        mesh = self.lines[name].model
        mesh.vertices = pts.ravel()
        mesh.colors = colors.ravel()
        mesh.generate()
        self.lines[name].enabled = True

    def destroy(self):
        for line in self.lines.values():
            destroy(line)
        self.lines.clear()