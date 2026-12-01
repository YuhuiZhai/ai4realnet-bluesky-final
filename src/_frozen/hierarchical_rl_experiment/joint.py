"""Joint, synchronized physical evaluation of newly selected trajectories.

This module never imports the simulator, advances it, or consults legacy traffic
forecasts. Path index k starts at k * DT seconds, including a final shortened
segment at capture. A shortened duration terminates that aircraft; zero padding
does not turn a captured aircraft into a stationary traffic obstacle.

Safety is lexicographic: (any violation, number of violating entities,
integral squared normalized collision deficit + restricted seconds + outside
seconds, total collision/restricted/outside occupancy seconds). An entity is an
unordered colliding pair, or an aircraft with either polygon violation (counted
once). All exposure terms are seconds, with no fitted coefficients. The final
selection then minimizes remaining alpha=1 global value (seconds), active flight
time, heading reversals, heading command effort (degrees), and normalized speed
command effort, in that order. Physical field energy is reported separately;
it is never added to a quantity with different units in the selection key.
"""

from itertools import combinations

import numpy as np
import shapely

from geometry import BC, D

# Identical to the unchanged lower-level planner's nominal control period.
DT = 10.0
TOL = 1e-7
_GX, _GW = np.polynomial.legendre.leggauss(64)
_FX, _FW = np.polynomial.legendre.leggauss(16)


def _unsafe_interval(relative, velocity, elapsed, radius):
    """Exact open interval where a linear relative path lies within radius."""
    a = float(velocity @ velocity)
    c = float(relative @ relative - radius * radius)
    if a <= 1e-24:
        return (0.0, elapsed) if c < 0 else None
    b = float(relative @ velocity)
    discriminant = b * b - a * c
    if discriminant <= 0:
        return None
    root = float(np.sqrt(discriminant))
    lo, hi = max(0.0, (-b - root) / a), min(elapsed, (-b + root) / a)
    return (lo, hi) if hi > lo else None


def _distance_integral(relative, velocity, lo, hi, closest_time, kernel):
    """Gauss integration split at CPA, resolving the zero-distance cusp."""
    edges = [lo, hi]
    if lo < closest_time < hi:
        edges.insert(1, closest_time)
    result = 0.0
    for start, end in zip(edges[:-1], edges[1:]):
        half = (end - start) / 2
        times = (start + end) / 2 + half * _GX
        distances = np.linalg.norm(relative + times[:, None] * velocity, axis=1)
        result += half * float(_GW @ kernel(distances))
    return result


def pair_segment(p0, p1, q0, q1, elapsed):
    """CPA and integrals for two synchronized straight segments (public for QA)."""
    if elapsed <= 0:
        return dict(min_separation=float('inf'), collision_duration_s=0.0,
                    collision_deficit_integral_s=0.0, traffic_integral_s=0.0)
    relative = np.asarray(p0, float) - np.asarray(q0, float)
    velocity = ((np.asarray(p1) - p0) - (np.asarray(q1) - q0)) / elapsed
    vv = float(velocity @ velocity)
    closest = float(np.clip(-(relative @ velocity) / vv, 0, elapsed)) if vv > 1e-24 else 0.0
    minimum = float(np.linalg.norm(relative + closest * velocity))
    interval = _unsafe_interval(relative, velocity, elapsed, D)
    duration = severity = traffic = 0.0
    if interval is not None:
        lo, hi = interval
        duration = hi - lo
        severity = _distance_integral(relative, velocity, lo, hi, closest,
                                      lambda distance: np.maximum(0, 1 - distance / D) ** 2)
    support = _unsafe_interval(relative, velocity, elapsed, D + BC)
    if support is not None:
        traffic = _distance_integral(relative, velocity, *support, closest,
                                     lambda distance: np.maximum(0, 1 - (distance - D) / BC))
    return dict(min_separation=minimum, collision_duration_s=duration,
                collision_deficit_integral_s=severity, traffic_integral_s=traffic)


def _polygon_seconds(p, q, elapsed, polygon, outside=False):
    """Exact interior occupancy, or strict exterior occupancy of the sector."""
    if polygon.is_empty:
        return elapsed if outside else 0.0
    length = float(np.linalg.norm(q - p))
    if length <= 1e-10:
        point = shapely.Point(p)
        occupied = not polygon.covers(point) if outside else polygon.contains(point)
        return elapsed * occupied
    line = shapely.LineString([p, q])
    if outside:
        occupied_length = line.difference(polygon).length
    else:
        clipped = line.intersection(polygon)
        occupied_length = clipped.length - clipped.intersection(polygon.boundary).length
    return elapsed * float(np.clip(occupied_length / length, 0, 1))


def _normalize_plan(name, plan, horizon):
    path = np.asarray(plan['path'], dtype=float)
    durations = np.asarray(plan['durations'], dtype=float)
    commands = np.asarray(plan['commands'], dtype=float)
    if durations.ndim != 1 or path.shape != (len(durations) + 1, 2) or commands.shape != (len(durations), 2):
        raise ValueError(f'{name}: incompatible path, durations, or commands shape')
    if not all(np.isfinite(item).all() for item in (path, durations, commands)):
        raise ValueError(f'{name}: non-finite trajectory')
    if np.any(durations < 0) or np.any(durations > DT + TOL):
        raise ValueError(f'{name}: durations must lie between 0 and DT')
    short = np.flatnonzero(durations < DT - TOL)
    capture_time = float('inf')
    if len(short):
        first = int(short[0])
        if np.any(durations[first + 1:] > TOL):
            raise ValueError(f'{name}: nonzero flight duration after capture')
        capture_time = first * DT + float(durations[first])
    elif plan.get('captured', False):
        capture_time = len(durations) * DT
    if len(durations) * DT < horizon - TOL and not np.isfinite(capture_time):
        raise ValueError(f'{name}: live trajectory does not cover requested horizon')
    segments = {}
    terminal = path[0].copy()
    for k, duration in enumerate(durations):
        elapsed = min(float(duration), max(0.0, horizon - k * DT))
        if elapsed <= TOL:
            continue
        endpoint = path[k] + (path[k + 1] - path[k]) * (elapsed / duration)
        segments[k] = (path[k], endpoint, elapsed)
        terminal = endpoint
    return path, commands, segments, terminal, capture_time <= horizon + TOL


def _value(function, position):
    value = float(np.asarray(function(np.asarray(position)[None, :])).reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError('Global terminal value must be finite')
    return value


def evaluate_joint(plans, geo, values, horizon=60.0, previous_commands=None):
    """Evaluate original candidate dictionaries as one simultaneously flown plan.

    ``values[id]`` must be the fixed global alpha=1 value function, in seconds.
    K can be 6, 12, or 18 (and other lengths for focused checks). ``previous_commands``
    is an optional id -> [heading, speed] map, included in reversal accounting.
    Heading effort uses the actual planner clipping of normalized command * 45
    to +/-25 degrees, scaled by active duration / DT. Speed effort has normalized
    command units because this API deliberately has no performance-envelope state.
    Polygon integrals use 16-point Gauss quadrature; pair risk uses 64 points per
    side of CPA on the exact finite-support intervals. Polygon occupancy is exact.
    """
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError('horizon must be finite and nonnegative')
    previous_commands = previous_commands or {}
    individuals, normalized, pairs = {}, {}, []
    for name in sorted(plans):
        path, commands, segments, terminal, captured = _normalize_plan(name, plans[name], horizon)
        normalized[name] = segments
        initial_value = _value(values[name], path[0])
        remaining = 0.0 if captured else _value(values[name], terminal)
        info = dict(initial_global_value_s=initial_value, remaining_global_value_s=remaining,
                    global_progress_s=initial_value - remaining, captured=bool(captured),
                    terminal_position=terminal.tolist(), active_flight_time_s=0.0,
                    restricted_s=0.0, outside_s=0.0, obstacle_energy=0.0,
                    boundary_energy=0.0, directed_traffic_energy=0.0,
                    min_separation=float('inf'), heading_effort_deg=0.0,
                    speed_effort_normalized=0.0, heading_reversals=0)
        prior_heading = float(np.asarray(previous_commands.get(name, [0., 0.]))[0])
        for k, (start, end, elapsed) in segments.items():
            sample = start + ((_FX + 1) / 2)[:, None] * (end - start)
            energy = elapsed / 2 * (_FW @ np.asarray(geo.risk(sample), dtype=float))
            info['obstacle_energy'] += float(energy[0])
            info['boundary_energy'] += float(energy[1])
            info['restricted_s'] += _polygon_seconds(start, end, elapsed, geo.obstacle)
            info['outside_s'] += _polygon_seconds(start, end, elapsed, geo.sector, outside=True)
            info['active_flight_time_s'] += elapsed
            command = commands[k]
            info['heading_effort_deg'] += abs(float(np.clip(command[0] * 45, -25, 25))) * elapsed / DT
            info['speed_effort_normalized'] += abs(float(command[1])) * elapsed / DT
            info['heading_reversals'] += int(float(command[0]) * prior_heading < -0.01)
            prior_heading = float(command[0])
        individuals[name] = info
    for first, second in combinations(sorted(plans), 2):
        result = dict(ids=[first, second], min_separation=float('inf'), collision_duration_s=0.0,
                      collision_deficit_integral_s=0.0, traffic_integral_s=0.0)
        for k in sorted(normalized[first].keys() & normalized[second].keys()):
            p, p1, dtp = normalized[first][k]
            q, q1, dtq = normalized[second][k]
            overlap = min(dtp, dtq)
            metrics = pair_segment(p, p + (p1 - p) * overlap / dtp,
                                   q, q + (q1 - q) * overlap / dtq, overlap)
            result['min_separation'] = min(result['min_separation'], metrics['min_separation'])
            for key in ('collision_duration_s', 'collision_deficit_integral_s', 'traffic_integral_s'):
                result[key] += metrics[key]
        result['violating'] = bool(result['collision_duration_s'] > TOL)
        # Each aircraft receives 2 * raw traffic field. One unordered pair thus
        # contributes 4 * its integral to the sum of directed aircraft fields.
        result['physical_traffic_energy'] = 4 * result['traffic_integral_s']
        for name in (first, second):
            individuals[name]['directed_traffic_energy'] += 2 * result['traffic_integral_s']
            individuals[name]['min_separation'] = min(individuals[name]['min_separation'], result['min_separation'])
        pairs.append(result)
    totals = dict(horizon_s=float(horizon), individual=individuals, pairs=pairs,
                  min_separation=min((pair['min_separation'] for pair in pairs), default=float('inf')))
    individual_keys = ('remaining_global_value_s', 'global_progress_s', 'active_flight_time_s',
                       'restricted_s', 'outside_s', 'obstacle_energy', 'boundary_energy',
                       'directed_traffic_energy', 'heading_reversals', 'heading_effort_deg',
                       'speed_effort_normalized')
    for key in individual_keys:
        totals[key] = sum(info[key] for info in individuals.values())
    for key in ('collision_duration_s', 'collision_deficit_integral_s'):
        totals[key] = sum(pair[key] for pair in pairs)
    totals['physical_energy'] = totals['obstacle_energy'] + totals['boundary_energy'] + totals['directed_traffic_energy']
    totals['violating_pairs'] = sum(pair['violating'] for pair in pairs)
    totals['violating_aircraft'] = sum(info['restricted_s'] > TOL or info['outside_s'] > TOL for info in individuals.values())
    totals['violating_entities'] = totals['violating_pairs'] + totals['violating_aircraft']
    totals['any_violation'] = bool(totals['violating_entities'])
    totals['unsafe_exposure_s'] = totals['collision_deficit_integral_s'] + totals['restricted_s'] + totals['outside_s']
    totals['unsafe_duration_s'] = totals['collision_duration_s'] + totals['restricted_s'] + totals['outside_s']
    # A minimum over no simultaneous pair exposure is undefined, not infinity.
    # Null keeps snapshots strict-JSON serializable without inventing a distance.
    for record in [totals, *individuals.values(), *pairs]:
        if not np.isfinite(record['min_separation']):
            record['min_separation'] = None
    return totals


def safety_key(metrics):
    """Physical safety ordering; see module docstring for units and counting."""
    return (int(metrics['any_violation']), metrics['violating_entities'],
            metrics['unsafe_exposure_s'], metrics['unsafe_duration_s'])


def selection_key(metrics):
    """Safety first, then fixed global value, flight time and control effort."""
    return safety_key(metrics) + (metrics['remaining_global_value_s'], metrics['active_flight_time_s'],
                                 metrics['heading_reversals'], metrics['heading_effort_deg'],
                                 metrics['speed_effort_normalized'])
