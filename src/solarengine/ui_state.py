from dataclasses import dataclass
from solarengine.data.presets import PRESETS
from solarengine.physics import constants as c

@dataclass
class UiState:
    time_rate: float = c.HOUR
    paused: bool = True
    preset_n: int = 0
    preset_speed: float = 1000.0
    preset_name_i: int = 0
    message: str | None = None
    message_time: float = 0.0
    trail_mode: int = 0

    @property
    def preset(self):
        return PRESETS[self.preset_n % len(PRESETS)]