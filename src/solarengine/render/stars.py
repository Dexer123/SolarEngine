import numpy as np

from ursina import Vec2, camera

from solarengine.render.markers import create_markers, create_labels, is_occluded, update_markers
from solarengine.data.stars import BRIGHT_STARS, star_directions
from solarengine.render.bodies import ursina_to_phys


class StarOverlay:
    def __init__(self):
        self.names = list(BRIGHT_STARS)
        self.dirs = star_directions()
        self.markers = create_markers(self.names, ["#FF00FF"] * len(self.names))   # пурпурные - не спутать с планетами
        self.labels = create_labels(self.names, self.names)
        self.show_stars = True
        
    def update(self, view, rel, radii):
        update_markers(self.markers, self.names, self.dirs * 0.5 * view.far / view.unit)
        for j, name in enumerate(self.names):
            rel_all = np.vstack([rel, self.dirs[j] * 1e30])
            radii_all = np.hstack([radii, [0]])
            if np.dot(ursina_to_phys(camera.forward), self.dirs[j]) > 0 and not is_occluded(len(rel), rel_all, radii_all) and self.show_stars:
                self.labels[name].position = self.markers[name].screen_position + Vec2(0.02, 0.02)
                self.markers[name].scale *= 2
                self.labels[name].enabled = True
            else:
                self.labels[name].enabled = False
                
    def toggle(self):
        self.show_stars = not self.show_stars
        for name in self.names:
            self.markers[name].enabled = self.show_stars