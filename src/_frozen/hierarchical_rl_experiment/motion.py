"""Pure observed-state counterfactual motion; never imports the simulator."""
import numpy as np
from planner import advance, DT


def copy_state(state):
    return {k: v.copy() if isinstance(v, np.ndarray) else list(v) if isinstance(v, list) else v
            for k, v in state.items()}


def advance_all(state, plans, goals):
    """Apply all first commands simultaneously with the unchanged bounded model.

    The current TAS/CAS ratio and performance envelope are frozen, rather than
    looking up future simulator performance. Captured aircraft leave traffic.
    """
    ids = list(state['ids'])
    commands = np.array([plans[a]['commands'][0] for a in ids])
    p, h, v, durations = advance(state['p'], state['h'], state['v'], commands,
                               state['increment'], state['vmin'], state['vmax'],
                               np.array([goals[a] for a in ids]))
    captured = np.linalg.norm(p - np.array([goals[a] for a in ids]), axis=1) <= 5000 + 1e-7
    new = copy_state(state)
    new.update(p=p, h=h % 360, v=v, cas=v / state['ratio'],
               velocity=v[:, None] * np.column_stack([np.cos(np.radians(h)), np.sin(np.radians(h))]),
               time=float(state.get('time', 0)) + DT)
    new['ids'] = [a for i, a in enumerate(ids) if not captured[i]]
    for key, value in list(new.items()):
        if isinstance(value, np.ndarray) and value.shape and value.shape[0] == len(ids):
            new[key] = value[~captured].copy()
    segments = {a: dict(endpoint=p[i].copy(), duration=float(durations[i]),
                       command=commands[i].copy(), captured=bool(captured[i])) for i, a in enumerate(ids)}
    return new, segments


def rollout(lower, state, priorities, horizon):
    """Fixed-priority, receding-horizon prediction, with original IDs retained."""
    if horizon <= 0 or horizon % DT:
        raise ValueError('Look-ahead must be a positive multiple of 10 seconds')
    ids = list(state['ids'])
    fixed = dict(priorities) if hasattr(priorities, 'keys') else dict(zip(ids, priorities))
    predicted = copy_state(state)
    accumulated = {a: dict(path=[state['p'][i].copy()], durations=[], commands=[], captured=False)
                   for i, a in enumerate(ids)}
    initial = None
    for _ in range(int(horizon / DT)):
        if predicted['ids']:
            plans = lower.plan(predicted, fixed)
            if initial is None:
                initial = plans
            predicted, segments = advance_all(predicted, plans, lower.goals)
        else:
            segments = {}
        for a in ids:
            item = accumulated[a]
            segment = segments.get(a)
            item['path'].append(segment['endpoint'] if segment else item['path'][-1].copy())
            item['durations'].append(segment['duration'] if segment else 0.)
            item['commands'].append(segment['command'] if segment else np.zeros(2))
            item['captured'] |= bool(segment and segment['captured'])
    for item in accumulated.values():
        for key in ['path', 'durations', 'commands']:
            item[key] = np.array(item[key])
    return initial or {}, accumulated
