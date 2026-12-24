from datetime import timedelta
from ursina import Text, Vec2, window, color
from solarengine.data.bodies import NAMES_RU
from solarengine.physics import constants as c

# ---------- чистые функции (без Ursina, проверяются print'ом) ----------
def format_rate(sim_seconds_per_second: float) -> str:
    """Скорость времени в читаемом виде: '10 сут/с', '2.5 лет/с'."""
    units = [
        ("лет", c.YEAR),
        ("сут", c.DAY),
        ("ч", c.HOUR),
        ("мин", 60),
        ("с", 1)
    ]
    x = abs(sim_seconds_per_second)
    sign = '-' if sim_seconds_per_second < 0 else ''
    for name, seconds in units:
        if x >= seconds:
            return f"{sign}{x / seconds:.1f} {name}/с"
    return f"{sim_seconds_per_second:.1f} с/с"

def format_distance(meters: float) -> str:
    """'12 345 км' вблизи, '5.20 а.е.' далеко."""
    if meters >= 0.01 * c.AU:
        return f"{meters / c.AU:.2f} а.е."
    else:
        return f"{meters / 1000:,.0f}".replace(",", " ") + " км"

def format_date(start_datetime, sim_t: float) -> str:
    return (start_datetime + timedelta(seconds=sim_t)).strftime('%Y-%m-%d %H:%M TDB')

# ---------- HUD ----------
class Hud:
    def __init__(self, start_datetime, jd0):
        self.start_datetime = start_datetime
        self.jd0 = jd0
        self.text = Text(text="", position = window.top_left + Vec2(0.02, -0.02), origin=(-0.5, 0.5), color=color.white)
        self.smooth_rate = 0.0
        self.update_interval = 0.1  # seconds
        self.timer = 0.0
        self.prev_sim_time = None
        
    def reset(self):
        self.prev_sim_time = None
        self.smooth_rate = 0.0

    def update(self, sim, time_rate, paused, steps, real_dt, body_info):
        if real_dt == 0:
            return
        sim_time = sim.t + sim.accumulator
        rate_now = (sim_time - self.prev_sim_time) / real_dt if self.prev_sim_time is not None else 0
        self.prev_sim_time = sim_time

        a = 0.8  # сглаживание
        
        self.smooth_rate = a * self.smooth_rate + (1 - a) * rate_now
        if paused:
            steps = 0
        
        self.timer += real_dt
        if self.timer < self.update_interval:
            return
        self.timer = 0.0
        
        modes = {"free": "свободный полёт", "orbit": "орбита", "flying": "перелёт", "top": "вид сверху", "morph": "переход"}
        
        date_str = format_date(self.start_datetime, sim.draw_time())
        jd_str = f"JD: {self.jd0 + sim.draw_time() / 86400:.5f}"
        rate_str = format_rate(time_rate)
        real_rate_str = format_rate(self.smooth_rate)
        steps_str = f"Steps: {steps}"
        mode_str = f"Режим: {modes.get(body_info.get('mode'), 'неизвестно')}"
        
        body_name_prefix = "Цель: " if body_info.get('following') else "Ближайшее: "
        body_name = body_info.get('name', 'Неизвестно')
        body_dist = body_info.get('dist_surface')
        body_disk = body_info.get('disk_px')
        body_far = body_info.get('far')
        body_near = body_info.get('near')
        body_preset = body_info.get('preset')
        body_preset_speed = body_info.get('preset_speed')
        body_aim_info = body_info.get('aim')
        body_message = body_info.get('message')

        dist_text = format_distance(body_dist) if body_dist > 0 else 'камера внутри'
        disk_text = f"{body_disk:.1f}px" if isinstance(body_disk, (int, float)) else 'н/д'

        body_str = f"{body_name_prefix}{body_name}\nРасстояние до поверхности: {dist_text}\nДиаметр на экране: {disk_text}\nКлип-плоскость: near={format_distance(body_near)}, far={format_distance(body_far)}\nПредустановка: {body_preset}, Скорость: {format_distance(body_preset_speed)}/с"
        if body_aim_info is not None:
            body_str += f"\nЗапуск: {body_aim_info["v"] / 1000:.1f} км/с (круговая {body_aim_info["v_c"] / 1000:.1f} км/с, 2-я космическая {body_aim_info["v_esc"] / 1000:.1f} км/с)"
            
            if body_aim_info["hill_shown"]:
                primary = NAMES_RU.get(sim.names[body_aim_info["primary"]], sim.names[body_aim_info["primary"]])
                zone_text = {"inside": "устойчиво", "edge": "на краю", "outside": f"вне сферы - утащит {primary}"}.get(body_aim_info["zone"], "неизвестно")
                body_str += f"\nСфера Хилла · {NAMES_RU.get(body_name, body_name)} (Главное тело: {primary}): {format_distance(body_aim_info["r_H"])}, точка {body_aim_info["r_over_rH"]:.2f} сферы Хилла - {zone_text}"
        if body_message is not None:
            body_str += f"\n{body_message}"
        status_str = "ПАУЗА" if paused else "ОТСТАЁМ" if sim.lagging else "OK"
        status_color = color.gray if paused else color.yellow if sim.lagging else color.white
        
        lines = [
            date_str,
            jd_str,
            f"Заказанная скорость: {rate_str}",
            f"Реальная скорость: {real_rate_str}",
            steps_str,
            mode_str,
            f"Статус: {status_str}",
            body_str
        ]
        
        self.text.text = '\n'.join(lines)
        self.text.color = status_color
        