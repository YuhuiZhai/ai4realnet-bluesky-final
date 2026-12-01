"""Synchronous priority/direction planning with exact unrestricted fallback."""
import numpy as np
from common import BASE
from geometry import D
from planner import candidate_order
from lower import LowerPlanner
from directional_kernel import (DirectionalKernel, HORIZON, FAMILY_MARGIN_M,
                                validated_reference, lateral_deviation, directional_path_cost)


def _freeze(value):
    if isinstance(value, np.ndarray):
        result = value.copy(); result.setflags(write=False); return result
    if isinstance(value, dict):
        return {key: _freeze(item) for key, item in value.items()}
    return value


def physical_feasible(candidate):
    return bool(candidate['outside'] <= 1e-7 and candidate['restricted'] <= 1e-7
                and candidate['min_separation'] >= D - 1e-6)


class DirectionalLowerPlanner:
    def __init__(self, geo, goals, configuration=None):
        self.geo = geo; self.goals = goals; self.conf = {**BASE, **(configuration or {})}
        if self.conf['alpha'] != 1 or self.conf['library'] != 'beam':
            raise ValueError('The primary directional ablation requires the fixed alpha-one beam')
        self.baseline = LowerPlanner(geo, goals, self.conf)
        self.planner = self.baseline.planner
        self.kernel = DirectionalKernel(self.planner)
        self.values = self.baseline.values
        self.families = {}; self.diversity = {}; self.last_diversity = {}
        self.last_fallbacks = {}; self.last_forecasts = {}

    def _decorate(self, candidate, state, aircraft, family, reference, eta, active, diversify):
        result = dict(candidate)
        side = {'U': 0, 'L': -1, 'R': 1}[family]
        result.setdefault('original_objective', candidate['objective'])
        result.setdefault('original_local_cost', candidate['local_cost'])
        result.setdefault('family_available', True)
        result.setdefault('first_turn_branch', int(np.sign(candidate['commands'][0, 0])))
        costs = {'L': 0., 'R': 0.}
        lateral = np.zeros(7)
        if active:
            costs = {name: directional_path_cost(candidate['path'], candidate['durations'], float(state.get('time', 0.)), reference, sign)
                     for name, sign in [('L', -1), ('R', 1)]}
            lateral = lateral_deviation(candidate['path'], float(state.get('time', 0.)) + np.r_[0., np.cumsum(candidate['durations'])], reference)
        cost = costs.get(family, 0.)
        result.setdefault('directional_cost', cost)
        result.setdefault('directional_penalty', eta * HORIZON * cost)
        result.update(family=family, family_side=side, direction_active=bool(active),
                      directional_costs=costs, eta=float(eta), lambda_direction_seconds=float(eta * HORIZON),
                      lateral_displacement_m=lateral, terminal_lateral_m=float(lateral[-1]),
                      achieved_side=int(np.sign(lateral[-1])) if abs(lateral[-1]) > FAMILY_MARGIN_M else 0,
                      family_conditioned=bool(diversify and active and side),
                      family_margin_m=FAMILY_MARGIN_M, physically_feasible=physical_feasible(candidate))
        result['family_feasible'] = bool(result['family_available'] and result['physically_feasible'])
        if active:
            result['reference'] = {key: reference[key] for key in ['position', 'heading', 'time', 'speed', 'activation']}
        else:
            result['reference'] = None
        destination_distance = np.linalg.norm(candidate['path'] - self.goals[aircraft], axis=-1)
        values = np.asarray(self.values[aircraft](candidate['path']))
        result['maximum_destination_distance_increase_m'] = float(max(0., np.max(destination_distance - destination_distance[0])))
        result['maximum_global_value_increase_s'] = float(max(0., np.max(values - values[0])))
        return _freeze(result)

    def _choose(self, families, requested_side, eta):
        if requested_side == 0:
            return families['U']
        # Rescore every available path against the requested fixed side. A path
        # generated for the other side is never secretly relabeled as requested.
        name = 'R' if requested_side > 0 else 'L'
        candidates = [c for c in families.values() if c['family_available']]
        safe = [c for c in candidates if c['physically_feasible']]
        if safe:
            candidates = safe
        objective = np.asarray([c['original_objective'] + eta * HORIZON * c['directional_costs'][name] for c in candidates])
        order = candidate_order(objective, np.asarray([c['outside'] for c in candidates]),
                                np.asarray([c['end_depth'] for c in candidates]),
                                np.asarray([c['min_separation'] for c in candidates]),
                                np.asarray([c['severity'] for c in candidates]), self.conf['filter'])
        i = int(order[0]); chosen = dict(candidates[i])
        chosen.update(objective=float(objective[i]),
                      local_cost=float(chosen['original_local_cost'] + eta * HORIZON * chosen['directional_costs'][name]),
                      directional_cost=float(chosen['directional_costs'][name]),
                      directional_penalty=float(eta * HORIZON * chosen['directional_costs'][name]),
                      requested_side=int(requested_side))
        return _freeze(chosen)

    def choose_from_families(self, families, requested_side, eta=1.):
        """Public soft-preference selection without regenerating any paths."""
        if requested_side not in [-1, 0, 1] or not np.isfinite(eta) or eta < 0:
            raise ValueError('Expected side -1/0/+1 and finite nonnegative eta')
        return self._choose(families, int(requested_side), float(eta))

    def plan(self, state, priorities, sides=None, references=None, diversify=False, eta=1.):
        """Return selected standard candidates and retain U/L/R in ``families``.

        References must supply a frozen north/east anchor, navigation heading,
        encounter time and speed. No current-heading reference is synthesized.
        With no active reference, or eta=0 and diversify=False, every standard
        selected candidate field is exactly the copied LowerPlanner result.
        ``sides=None`` builds active families but returns U, for upper selection.
        """
        ids = list(state['ids']); eta = float(eta)
        if not np.isfinite(eta) or eta < 0:
            raise ValueError('eta must be finite and nonnegative')
        if sides is None:
            side_by_id = {a: 0 for a in ids}
        elif hasattr(sides, 'keys'):
            side_by_id = {a: sides.get(a, 0) for a in ids}
        else:
            if len(sides) != len(ids):
                raise ValueError('Sides must align with active aircraft')
            side_by_id = dict(zip(ids, sides))
        if any(side not in [-1, 0, 1] for side in side_by_id.values()):
            raise ValueError('Sides must be -1, 0, or +1')
        references = references or {}
        if any(side_by_id[a] and a not in references for a in ids):
            raise ValueError('Every requested side requires an explicit encounter reference')
        baseline = self.baseline.plan(state, priorities)
        self.kernel.synchronize(self.planner)
        self.priorities = self.baseline.priorities.copy(); self.weights = self.baseline.weights.copy()
        selected = {}; self.families = {}; self.diversity = {}; self.last_fallbacks = {}
        self.last_forecasts = dict(self.baseline.last_forecasts)
        for own, aircraft in enumerate(ids):
            reference = validated_reference(references[aircraft]) if aircraft in references else None
            active = reference is not None and bool(np.any(reference['activation'] > 0))
            families = {'U': self._decorate(baseline[aircraft], state, aircraft, 'U', reference, eta, active, diversify)}
            search = {}
            for family, side in [('L', -1), ('R', 1)]:
                if active and (eta != 0 or diversify):
                    candidate, _, details = self.kernel.candidate(state, own, reference, side, eta, diversify)
                    search[family] = details
                else:
                    candidate = baseline[aircraft]
                    search[family] = dict(beam_capacity=0, shared_exact_U=True, partitioned=False, family_available=True)
                families[family] = self._decorate(candidate, state, aircraft, family, reference, eta, active, diversify)
            self.families[aircraft] = families
            available = [candidate for candidate in families.values() if candidate['family_available']]
            unique_paths = {candidate['path'].tobytes() for candidate in available}
            unique_commands = {candidate['commands'][0].tobytes() for candidate in available}
            max_separation = max((float(np.linalg.norm(a['path'] - b['path'], axis=-1).max())
                                  for a in available for b in available), default=0.)
            self.diversity[aircraft] = dict(active=bool(active), distinct_candidates=len(unique_paths),
                distinct_first_commands=len(unique_commands), different_first_commands=len(unique_commands) > 1,
                maximum_spatial_separation_m=max_separation,
                physically_feasible_candidates=sum(candidate['physically_feasible'] for candidate in available),
                distinct_physically_feasible_candidates=len({candidate['path'].tobytes() for candidate in available if candidate['physically_feasible']}),
                left_right_collapsed=bool(np.array_equal(families['L']['path'], families['R']['path'])),
                available_families=[name for name, candidate in families.items() if candidate['family_available']],
                nominal_total_beam_capacity=48 if active and (eta != 0 or diversify) else 16,
                unrestricted_beam_capacity=16, searches=search)
            # eta=0 penalty-only is an explicit exact-baseline ablation.
            chosen = (families['U'] if not active or (eta == 0 and not diversify)
                      else self._choose(families, int(side_by_id[aircraft]), eta))
            selected[aircraft] = chosen
            self.last_fallbacks[aircraft] = bool(chosen['outside'] > 1e-7 or (self.conf['filter'] and chosen['min_separation'] < D - 1e-6))
        active_diagnostics = [row for row in self.diversity.values() if row['active']]
        self.last_diversity = dict(aircraft=self.diversity, active_reference_aircraft=len(active_diagnostics),
                                  fraction_active_with_different_first_commands=float(np.mean([row['different_first_commands'] for row in active_diagnostics])) if active_diagnostics else 0.)
        return selected
