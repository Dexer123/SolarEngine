from time import perf_counter
from .gravity import accelerations
from .integrators import verlet_step

class Simulation:
    def __init__(self, names, pos, vel, mass, dt):
        self.names = names
        self.pos = pos
        self.vel = vel
        self.mass = mass
        self.dt = dt
        self.acc = accelerations(pos, mass)
        self.t = 0.0 # сим. секунды от даты JSON
        self.t_prev = 0.0
        self.accumulator = 0.0
        self.pos_prev = pos.copy()
        self.h_last = dt
        self.lagging = False  # True, если не успеваем за реальным временем (требуется ускорение)

    def step(self, dt):
        """Ровно один шаг физики."""
        self.pos_prev = self.pos.copy()
        self.h_last = dt
        self.pos, self.vel, self.acc = verlet_step(self.pos, self.vel, self.acc, self.mass, dt)
        self.t_prev = self.t
        self.t += dt

    def advance(self, real_dt, time_rate, budget=0.008):
        """Продвинуть время на real_dt*time_rate сим. секунд через аккумулятор.
        budget - сколько РЕАЛЬНЫХ секунд за кадр можно тратить на физику.
        Возвращает число сделанных шагов."""
        self.accumulator += real_dt * time_rate
        steps = 0
        h = self.dt if self.accumulator >= 0 else -self.dt
        t_start = perf_counter()
        while abs(self.accumulator) >= abs(h) and perf_counter() - t_start < budget:
            self.step(h)
            self.accumulator -= h
            steps += 1
        if abs(self.accumulator) >= abs(h):
            self.lagging = True
            self.accumulator = 0.0
        else:
            self.lagging = False
        return steps
    
    def draw_time(self):
        """Время, соответствующее draw_positions()."""
        return self.t_prev + self.accumulator
            
    def draw_positions(self):
        """Позиции для отрисовки: между двумя последними шагами."""
        alpha = self.accumulator / self.h_last if self.h_last != 0 else 0
        return self.pos_prev + alpha * (self.pos - self.pos_prev)
