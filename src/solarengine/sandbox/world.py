import numpy as np

from datetime import datetime

from ursina import destroy

from solarengine.data.bodies import MARKER_COLORS, NAMES_RU, RADIUS, masses
from solarengine.data.horizons import load_codes, load_date, load_initial_conditions, load_jd
from solarengine.physics import constants as c
from solarengine.physics.simulation import Simulation
from solarengine.render.bodies import create_entities, update_entities, update_rotation
from solarengine.render.markers import create_labels, create_markers, update_labels, update_markers
from solarengine.render.trails import Trails


class World:
    """Всё, что живёт до сброса: физика + визуал тел."""
    def __init__(self, data_path):
        names, pos, vel = load_initial_conditions(data_path)
        codes = load_codes(data_path)
        mass = masses([codes[n] for n in names])
        radii = np.array([RADIUS[n] for n in names])
        self.date = datetime.strptime(load_date(data_path), "%Y-%m-%d")
        self.jd0 = load_jd(data_path)
        self.sim = Simulation(names, pos, vel, mass, radii, dt=3600)
        self.entities = create_entities(names)
        self.markers = create_markers(names, [MARKER_COLORS[n] for n in names])
        self.labels = create_labels(names, [NAMES_RU[n] for n in names])
        self.trails = Trails()

    def remove_visuals(self, name):
        for d in [self.entities, self.markers, self.labels]:
            destroy(d[name])
            del d[name]        
        if name == "Saturn": destroy(self.entities["SaturnRing"]); del self.entities["SaturnRing"]

    def destroy(self):
        for d in [self.entities, self.markers, self.labels]:
            for e in list(d.values()):
                destroy(e)
            d.clear()
        self.trails.destroy()

    def apply_merges(self):
        """Убрать визуал поглощённых тел. Возвращает [(выживший, поглощённый), ...]."""
        replaced = []
        for surv, rem, s in self.sim.merges:
            self.remove_visuals(rem)
            replaced.append((surv, rem))
        self.sim.merges.clear()
        return replaced

    def update_visuals(self, draw, cam_pos, view):
        """Вращение, кольцо, сферы, маркеры и подписи тел для текущего кадра."""
        sim = self.sim
        update_rotation(self.entities, sim.names, self.jd0 + sim.draw_time() / c.DAY)

        if "Saturn" in sim.names:   # кольцо не растёт вместе с Сатурном при слиянии
            i = sim.names.index("Saturn")
            self.entities["SaturnRing"].scale = RADIUS["Saturn"] / sim.radius[i]

        rel_c, _ = update_entities(self.entities, sim.names, draw, sim.radius, cam_pos, view.D, view.k, view.unit)
        update_markers(self.markers, sim.names, rel_c / view.unit)
        update_labels(self.labels, self.entities, sim.names, rel_c, draw - cam_pos, sim.radius, sim.mass)
