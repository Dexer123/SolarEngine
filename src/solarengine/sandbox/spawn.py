from solarengine.render.bodies import create_entity
from solarengine.render.markers import create_markers, create_labels

def spawn(sim, entities, markers, labels, preset, name, ref, p_rel, v_rel):
    """Создать тело. p_rel, v_rel - ОТНОСИТЕЛЬНО тела с индексом ref, оси физики (м, м/с).
    entities, markers, labels - словари из main.py, дополняются на месте."""
    p_abs = sim.pos[ref] + p_rel
    v_abs = sim.vel[ref] + v_rel
    p_prev_abs = sim.pos_prev[ref] + p_rel
    m = preset.mass
    r = preset.radius_m(m)
    i = sim.add_body(name, p_abs, v_abs, m, r, p_prev_abs)
    entities[name] = create_entity(name, r, preset.texture, preset.emissive)
    markers.update(create_markers([name], [preset.color]))
    labels.update(create_labels([name], [name]))
    return i