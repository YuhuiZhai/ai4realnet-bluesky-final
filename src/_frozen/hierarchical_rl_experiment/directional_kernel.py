"""Soft fixed-frame lateral cost and explicitly partitioned alpha-one beams.

Coordinates are north/east; navigation heading increases clockwise from north.
The U beam remains the copied lower planner. Each conditioned beam has width16,
split 6/5/5 over straight/negative/positive *first* heading commands. Those early
controls are diversity strata, not encounter-side labels. L/R membership is
decided by terminal lateral displacement in the supplied fixed reference frame.
"""
import numpy as np
from geometry import D, phi, occupancy, signed, V0
from planner import DT, STEPS, WIDTH, PRIMITIVES, advance, traffic_forecast, candidate_order, unique_beam
from fixed_kernel import FIXED_ALPHAS
from priority import PriorityPlanner

HORIZON = STEPS * DT
FAMILY_MARGIN_M = 1.0
BRANCH_CAPACITIES = ((0, 6), (-1, 5), (1, 5))


def reference_axes(heading):
    angle = np.radians(float(heading))
    forward = np.array([np.cos(angle), np.sin(angle)])
    right = np.array([-np.sin(angle), np.cos(angle)])
    return forward, right


def validated_reference(reference):
    """Validate/copy supplied anchors; never infer or rotate their heading."""
    result = dict(reference)
    result['position'] = np.asarray(reference['position'], float).copy()
    if result['position'].shape != (2,) or not np.isfinite(result['position']).all():
        raise ValueError('Reference position must be a finite north/east vector')
    for key in ['heading', 'time', 'speed']:
        result[key] = float(reference[key])
        if not np.isfinite(result[key]):
            raise ValueError('Reference heading, time and speed must be finite')
    if result['speed'] < 0:
        raise ValueError('Reference speed must be nonnegative')
    activation = np.asarray(reference.get('activation', 1.), float)
    if activation.shape not in [(), (STEPS,)] or not np.isfinite(activation).all() or np.any(activation < 0):
        raise ValueError('Activation must be nonnegative scalar or six segment weights')
    result['activation'] = activation.copy()
    return result


def lateral_deviation(position, absolute_time, reference):
    forward, right = reference_axes(reference['heading'])
    predicted = (np.asarray(reference['position']) +
                 (np.asarray(absolute_time) - reference['time'])[..., None] * reference['speed'] * forward)
    return np.sum((np.asarray(position) - predicted) * right, axis=-1)


def positive_linear_integral(start, end, duration):
    """Exact integral of max(linear(start,end),0), including zero crossings."""
    a, b, dt = np.broadcast_arrays(np.asarray(start, float), np.asarray(end, float), np.asarray(duration, float))
    both = (a >= 0) & (b >= 0)
    rising = (a < 0) & (b > 0)
    falling = (a > 0) & (b < 0)
    value = np.where(both, (a + b) * .5, 0.)
    value += np.divide(b * b, 2 * (b - a), out=np.zeros_like(value), where=rising)
    value += np.divide(a * a, 2 * (a - b), out=np.zeros_like(value), where=falling)
    return value * dt


def directional_segment(p, q, duration, start_time, reference, side, step):
    d0 = lateral_deviation(p, start_time, reference)
    d1 = lateral_deviation(q, np.asarray(start_time) + duration, reference)
    activation = reference['activation']
    weight = activation if np.ndim(activation) == 0 else activation[step]
    return weight * positive_linear_integral(-side * d0, -side * d1, duration)


def directional_path_cost(path, durations, start_time, reference, side):
    if side == 0:
        return 0.
    integral = sum(float(directional_segment(path[k], path[k + 1], durations[k],
                                            start_time + k * DT, reference, side, k))
                   for k in range(STEPS))
    return integral / (HORIZON * D)


def partitioned_beam(order, position, heading, speed, first_turn, admissible):
    """Retain all three early controls while keeping the copied state bins."""
    bins = np.column_stack([np.rint(position / 250).astype(int),
                            np.rint((heading % 360) / 5).astype(int), np.rint(speed).astype(int)])
    selected = []
    for branch, width in BRANCH_CAPACITIES:
        eligible = order[first_turn[order] == branch]
        if not len(eligible):
            raise AssertionError('Every first-turn stratum must remain represented')
        # Preserve side-conditioned proposals even when unsafe. Physical safety
        # orders the proposals *within* that family; the untouched U proposal
        # and upper joint selector remain responsible for rejecting unsafe sides.
        conditioned = eligible[admissible[eligible]]
        if len(conditioned):
            eligible = conditioned
        _, first = np.unique(bins[eligible], axis=0, return_index=True)
        take = eligible[np.sort(first)[:width]]
        selected.extend(np.pad(take, (0, width - len(take)), mode='edge'))
    return np.asarray(selected, int)


class DirectionalKernel(PriorityPlanner):
    def __init__(self, baseline):
        self.geo = baseline.geo
        self.goals = baseline.goals
        self.conf = baseline.conf
        self.values = baseline.values

    def synchronize(self, baseline):
        self.ids = list(baseline.ids)
        self.weights = baseline.weights.copy()

    def candidate(self, state, own, reference, side, eta, diversify):
        goal = self.goals[state['ids'][own]]
        values = self.values[state['ids'][own]]
        forecast = traffic_forecast(state, own, self.conf['traffic'])
        start_time = float(state.get('time', 0.))
        p = np.broadcast_to(state['p'][own], (1, 1, 2)).copy()
        h = np.full((1, 1), state['h'][own]); v = np.full((1, 1), state['v'][own])
        paths = p[:, :, None, :]; commands = np.zeros((1, 1, 0, 2)); durations = np.zeros((1, 1, 0))
        cost = np.zeros((1, 1)); direction = cost.copy(); first_turn = np.zeros((1, 1), int)
        mins = np.full((1, 1), np.inf); severity = cost.copy(); outside = cost.copy(); restricted = cost.copy()
        raw = np.zeros((1, 1, 3)); maximum = raw.copy(); components = raw.copy()
        for k in range(STEPS):
            b = p.shape[1]; cmd = np.tile(PRIMITIVES, (1, b, 1))
            p0 = np.repeat(p, 15, axis=1); hh = np.repeat(h, 15, axis=1); vv = np.repeat(v, 15, axis=1)
            q, hnext, vnext, dt = advance(p0, hh, vv, cmd, state['increment'][own], state['vmin'][own], state['vmax'][own], goal)
            fixed = self.geo.risk((p0 + q) / 2); traffic, sep, sev = self.traffic_segment(p0, q, dt, forecast, k, own)
            risk = np.concatenate([fixed, traffic[..., None]], -1)
            inside = occupancy(p0, q, self.geo.obstacle); out = 1 - occupancy(p0, q, self.geo.sector)
            transformed = phi(risk, FIXED_ALPHAS[:, None, None])
            transformed[..., 0] = np.maximum(transformed[..., 0], inside * phi(1., FIXED_ALPHAS[:, None]))
            newcomponents = np.repeat(components, 15, axis=1) + transformed * dt[..., None] * np.array([1, 1, 2])
            newcost = np.repeat(cost, 15, axis=1) + dt + np.sum(transformed * dt[..., None] * np.array([1, 1, 2]), axis=-1)
            newdirection = np.repeat(direction, 15, axis=1) + directional_segment(p0, q, dt, start_time + k * DT, reference, side, k)
            newmins = np.minimum(np.repeat(mins, 15, axis=1), sep); newseverity = np.repeat(severity, 15, axis=1) + sev
            newoutside = np.repeat(outside, 15, axis=1) + out * dt; newrestricted = np.repeat(restricted, 15, axis=1) + inside * dt
            newraw = np.repeat(raw, 15, axis=1) + risk * dt[..., None]
            newmaximum = np.maximum(np.repeat(maximum, 15, axis=1), np.where(dt[..., None] > 0, risk, 0))
            newfirst = np.sign(cmd[..., 0]).astype(int) if k == 0 else np.repeat(first_turn, 15, axis=1)
            terminal = np.stack([values[a](q[i]) for i, a in enumerate(FIXED_ALPHAS)])
            captured = np.repeat(durations.sum(-1), 15, axis=1) + dt < (k + 1) * DT - 1e-7
            terminal = np.where(captured, 0., terminal)
            enddepth = np.maximum(0, -signed(q, self.geo.sector, True))
            order = candidate_order(newcost[0] + eta * newdirection[0] / D + terminal[0],
                                    newoutside[0], enddepth[0], newmins[0], newseverity[0], self.conf['filter'])
            initial_lateral = float(lateral_deviation(state['p'][own], start_time, reference))
            next_lateral = lateral_deviation(q[0], start_time + k * DT + dt[0], reference)
            first_position = q[0] if k == 0 else np.repeat(paths[0, :, 1], 15, axis=0)
            first_duration = dt[0] if k == 0 else np.repeat(durations[0, :, 0], 15, axis=0)
            first_lateral = lateral_deviation(first_position, start_time + first_duration, reference)
            already_on_side = side * initial_lateral > FAMILY_MARGIN_M
            early = already_on_side | (side * (first_lateral - initial_lateral) > FAMILY_MARGIN_M)
            progress = ((side * next_lateral > FAMILY_MARGIN_M) if already_on_side
                        else (side * (next_lateral - initial_lateral) > FAMILY_MARGIN_M))
            admissible = early & progress
            take = (partitioned_beam(order, q[0], hnext[0], vnext[0], newfirst[0], admissible) if diversify
                    else unique_beam(order, q[0], hnext[0], vnext[0]))
            idx = take[None, :]; ai = np.arange(1)[:, None]
            paths = np.concatenate([np.repeat(paths, 15, axis=1), q[:, :, None, :]], axis=2)[ai, idx]
            commands = np.concatenate([np.repeat(commands, 15, axis=1), cmd[:, :, None, :]], axis=2)[ai, idx]
            durations = np.concatenate([np.repeat(durations, 15, axis=1), dt[:, :, None]], axis=2)[ai, idx]
            p = q[ai, idx]; h = hnext[ai, idx]; v = vnext[ai, idx]
            cost = newcost[ai, idx]; direction = newdirection[ai, idx]; first_turn = newfirst[ai, idx]
            mins = newmins[ai, idx]; severity = newseverity[ai, idx]; outside = newoutside[ai, idx]; restricted = newrestricted[ai, idx]
            raw = newraw[ai, idx]; maximum = newmaximum[ai, idx]; components = newcomponents[ai, idx]
        terminal = values[1](p[0]); terminal = np.where(durations[0].sum(-1) < HORIZON - 1e-7, 0., terminal)
        enddepth = np.maximum(0, -signed(p[0], self.geo.sector, True))
        objective = cost[0] + terminal + eta * direction[0] / D
        order = candidate_order(objective, outside[0], enddepth, mins[0], severity[0], self.conf['filter'])
        lateral = lateral_deviation(p[0], start_time + durations[0].sum(-1), reference)
        initial_lateral = lateral_deviation(paths[0, :, 0], start_time, reference)
        first_lateral = lateral_deviation(paths[0, :, 1], start_time + durations[0, :, 0], reference)
        # From the reference/opposite side, retain a genuinely early lateral
        # branch toward the requested fixed side. Already on that side, allow
        # straight flight or return turns rather than forcing another circle.
        early_branch = ((side * initial_lateral > FAMILY_MARGIN_M) |
                        (side * (first_lateral - initial_lateral) > FAMILY_MARGIN_M))
        membership = (side * lateral > FAMILY_MARGIN_M) & early_branch
        available = bool(np.any(membership)) if diversify else True
        eligible = order[membership[order]] if diversify and available else order
        j = int(eligible[0])
        c = dict(alpha=1, path=paths[0, j], commands=commands[0, j], durations=durations[0, j],
                 objective=float(objective[j]), local_cost=float(cost[0, j] + eta * direction[0, j] / D),
                 terminal=float(terminal[j]), travel=float(durations[0, j].sum()), raw_risk=raw[0, j],
                 max_risk=maximum[0, j], components=components[0, j], min_separation=float(mins[0, j]),
                 severity=float(severity[0, j]), outside=float(outside[0, j]), restricted=float(restricted[0, j]),
                 end_depth=float(enddepth[j]), remaining_nominal=float(max(0, np.linalg.norm(p[0, j] - goal) - 5000) / V0),
                 original_objective=float(cost[0, j] + terminal[j]), original_local_cost=float(cost[0, j]),
                 directional_cost=float(direction[0, j] / (HORIZON * D)),
                 directional_penalty=float(eta * direction[0, j] / D), family_available=available,
                 first_turn_branch=int(first_turn[0, j]))
        diagnostics = dict(beam_capacity=WIDTH, partitioned=bool(diversify),
                           first_turn_counts={str(branch): int((first_turn[0] == branch).sum()) for branch, _ in BRANCH_CAPACITIES},
                           fixed_side_members=int(membership.sum()), early_branch_members=int(early_branch.sum()),
                           terminal_lateral_min_m=float(lateral.min()),
                           terminal_lateral_max_m=float(lateral.max()), family_available=available)
        return c, forecast, diagnostics
