from .gravity import accelerations

def verlet_step(pos, vel, acc, mass, dt):
    """Возвращает (pos, vel, acc) на t+dt."""
    new_pos = pos + vel * dt + 0.5 * acc * dt**2
    new_acc = accelerations(new_pos, mass)
    new_vel = vel + 0.5 * (acc + new_acc) * dt
    return new_pos, new_vel, new_acc
    
def euler_step(pos, vel, acc, mass, dt):
    new_pos = pos + vel * dt
    new_vel = vel + acc * dt
    new_acc = accelerations(new_pos, mass)
    return new_pos, new_vel, new_acc
    
def rk4_step(pos, vel, acc, mass, dt):
    """Классический RK4 для r'' = a(r). Возвращает (pos, vel, acc) на t+dt."""
    k1r = vel
    k1v = acc

    k2r = vel + 0.5 * k1v * dt
    k2v = accelerations(pos + 0.5 * k1r * dt, mass)
    
    k3r = vel + 0.5 * k2v * dt
    k3v = accelerations(pos + 0.5 * k2r * dt, mass)
    
    k4r = vel + k3v * dt
    k4v = accelerations(pos + k3r * dt, mass)

    new_pos = pos + (dt / 6) * (k1r + 2 * k2r + 2 * k3r + k4r)
    new_vel = vel + (dt / 6) * (k1v + 2 * k2v + 2 * k3v + k4v)
    new_acc = accelerations(new_pos, mass)

    return new_pos, new_vel, new_acc