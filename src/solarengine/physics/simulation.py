import numpy as np
from time import perf_counter

from solarengine.physics.collisions import first_contacts
from .gravity import accelerations
from .integrators import verlet_step

class Simulation:
    def __init__(self, names, pos, vel, mass, radius, dt):
        self.names = names
        self.pos = pos
        self.vel = vel
        self.mass = mass
        self.radius = radius
        self.dt = dt
        self.acc = accelerations(pos, mass)
        self.merges = []
        self.check_collisions = False
        self.t = 0.0 # сим. секунды от даты JSON
        self.t_prev = 0.0
        self.accumulator = 0.0
        self.pos_prev = pos.copy()
        self.h_last = dt
        self.lagging = False  # True, если не успеваем за реальным временем (требуется ускорение)
        self.contacts = []  # список контактов, найденных на последнем шаге

    def step(self, dt):
        """Ровно один шаг физики."""
        self.pos_prev = self.pos.copy()
        self.h_last = dt
        self.pos, self.vel, self.acc = verlet_step(self.pos, self.vel, self.acc, self.mass, dt)
        if self.check_collisions:
            self.contacts = first_contacts(self.pos_prev, self.pos, self.radius)
            while self.contacts:
                i, j, s = self.contacts[0]
                name_i, name_j = self.names[i], self.names[j]
                surv, rem = self.merge(i, j)

                self.merges.append((name_i if surv == i else name_j, name_j if rem == j else name_i, s))
                self.contacts = first_contacts(self.pos_prev, self.pos, self.radius)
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

    def add_body(self, name, p, v, m, r, p_prev):
        """Добавить тело, вернуть его индекс."""
        self.check_collisions = True
        assert name not in self.names
        self.names.append(name)
        self.pos = np.vstack([self.pos, p])
        self.vel = np.vstack([self.vel, v])
        self.pos_prev = np.vstack([self.pos_prev, p_prev])
        self.mass = np.append(self.mass, m)
        self.acc = accelerations(self.pos, self.mass)
        self.radius = np.append(self.radius, r)
        return len(self.names) - 1
    
    def remap(self, k, removed, survivor):
        """Перенумеровать индекс k после удаления removed и выживания survivor."""
        if k == removed:
            return survivor - 1 if survivor > removed else survivor
        elif k > removed:
            return k - 1
        else:
            return k
    
    def merge(self, i, j):
        """Слить пару (i, j). Выживает более массивное тело (его имя и текстура), а если одно из них Солнце - Солнце.
        Возвращает (survivor, removed) - индексы ДО удаления."""
        m1, m2 = self.mass[i], self.mass[j]
        v1, v2 = self.vel[i].copy(), self.vel[j].copy()
        r1, r2 = self.radius[i], self.radius[j]
        removed = i if m1 < m2 else j
        survivor = j if removed == i else i
        if self.names[removed] == "Sun":
            removed, survivor = survivor, removed  # Солнце не должно исчезать
            
        m = m1 + m2
        self.mass[survivor] = m1 + m2
        self.vel[survivor] = (m1 * v1 + m2 * v2) / m
        self.pos[survivor] = (m1 * self.pos[i] + m2 * self.pos[j]) / m
        self.pos_prev[survivor] = (m1 * self.pos_prev[i] + m2 * self.pos_prev[j]) / m
        self.radius[survivor] = (r1**3 + r2**3)**(1/3)
        
        self.pos = np.delete(self.pos, removed, axis=0)
        self.vel = np.delete(self.vel, removed, axis=0)
        self.pos_prev = np.delete(self.pos_prev, removed, axis=0)
        self.mass = np.delete(self.mass, removed)
        self.radius = np.delete(self.radius, removed)
        del self.names[removed]
        
        self.acc = accelerations(self.pos, self.mass)
        
        return survivor, removed