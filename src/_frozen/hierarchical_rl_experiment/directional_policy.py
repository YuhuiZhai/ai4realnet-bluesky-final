"""Bounded directional coordination over unchanged joint physical metrics.

P0/PR/L2HE delegate to the copied baseline policy. D1 is instantaneous right
preference with U safety alternatives. D2/D4 retain encounter anchors and sides.
D3 and D3_penalty have identical upper assignment/selection rules; only lower
candidate diversification differs. D5 predicts fixed priority/side assignments
with the unchanged advance_all model, without simulator access.

Every candidate covers all active aircraft. Safe available assignments beat
unsafe ones. Persistence never overrides this rule. The clear-improvement
threshold is the copied encounter rule: max(10 seconds, 5% remaining global V).
Actors leaving the current conflict graph release their directional reference
immediately. No claim of global feasibility follows from a bounded search.
"""
import copy
import time
import numpy as np

from geometry import D
from joint import evaluate_joint, safety_key, selection_key
from motion import advance_all
from policy import PriorityPolicy, ProgressTracker, conflict_graph, candidate_vectors
from priority import reference_risks


FAMILY = {-1: 'L', 0: 'U', 1: 'R'}
PAIR_PATTERNS = [(1, 1), (-1, -1), (1, -1), (-1, 1), (0, 0),
                 (1, 0), (-1, 0), (0, 1), (0, -1)]


def own_right_defaults(state, graph):
    """Head-on means opposing headings within30deg and both LOS within45deg."""
    ids = list(state['ids']); index = {a: i for i, a in enumerate(ids)}
    sides = {a: 0 for a in ids}; pairs = []
    unit = np.column_stack((np.cos(np.radians(state['h'])), np.sin(np.radians(state['h']))))
    for edge in graph['edges']:
        a, b = edge['ids']; i, j = index[a], index[b]
        offset = state['p'][j] - state['p'][i]; length = np.linalg.norm(offset)
        if length <= 1e-9:
            continue
        line = offset / length
        if unit[i] @ unit[j] <= -np.cos(np.radians(30)) and unit[i] @ line >= np.sqrt(.5) and unit[j] @ -line >= np.sqrt(.5):
            sides[a] = sides[b] = 1; pairs.append([a, b])
    return sides, pairs


def side_assignments(ids, components, previous=None, default=None, budget=16, adaptive=True):
    """Nine complete pair designs; bounded whole-system designs for larger sets.

    For multiple components, aligned pair patterns and single-component changes
    are used, not an exponential Cartesian product. Zero and previous are always
    retained. Default budget16 covers all nine two-aircraft assignments.
    """
    if not 2 <= int(budget) <= 16:
        raise ValueError('directional_budget must be between2 and16')
    active = {a for component in components for a in component}
    previous = previous or {}; default = default or {}
    choices, labels = [], []
    def add(values, label):
        item = {a: int(values.get(a, 0)) if a in active else 0 for a in ids}
        if any(s not in FAMILY for s in item.values()):
            raise ValueError('Sides must be -1,0,+1')
        if item not in choices and len(choices) < budget:
            choices.append(item); labels.append(label)
    add({}, 'unrestricted')
    add(previous, 'previous_side')
    add(default, 'default_side')
    if adaptive:
        for k, pair in enumerate(PAIR_PATTERNS):
            add({a: pair[i % 2] for component in components for i, a in enumerate(component)}, f'pattern_{k}')
        for component in components:
            for pair in PAIR_PATTERNS:
                values = dict(default)
                values.update({a: pair[i % 2] for i, a in enumerate(component)})
                add(values, 'component_' + '_'.join(component))
    else:
        # Lightweight convention: retain the requested side plus U alternatives.
        for a in sorted(active):
            values = dict(default); values[a] = 0; add(values, 'release_' + a)
            add({a: default.get(a, 1)}, 'only_' + a)
    pair_complete = len(active) == 2 and len(choices) == 9
    return choices, labels, dict(budget=int(budget), evaluated=len(choices),
                               complete_two_aircraft_assignments=pair_complete,
                               exhaustive=not active or pair_complete,
                               whole_system_scoring=True, outsiders_side_zero=True)


def choose_families(families, sides, ids, soft_chooser=None):
    selected, unavailable = {}, []
    for a in ids:
        if soft_chooser is not None:
            selected[a] = soft_chooser(families[a], int(sides.get(a, 0)))
            continue
        family = families[a][FAMILY[int(sides.get(a, 0))]]
        if not family.get('family_available', True):
            unavailable.append(a); family = families[a]['U']
        selected[a] = family
    return selected, unavailable


def directional_rollout(lower, state, priorities, sides, references, horizon=120., eta=1., initial_families=None, diversify=True):
    """Fixed-assignment synchronous model rollout; never advances a simulator.

    Unavailable requested families are replaced with U only for diagnostics and
    mark the assignment ineligible. Captured actors have a zero-duration suffix.
    Frozen references retain their absolute encounter time throughout rollout.
    """
    if horizon <= 0 or horizon % 10:
        raise ValueError('Directional horizon must be a positive multiple of10s')
    ids = list(state['ids']); predicted = copy.deepcopy(state)
    fixed = dict(priorities) if hasattr(priorities, 'keys') else dict(zip(ids, priorities))
    paths = {a: dict(path=[state['p'][i].copy()], durations=[], commands=[], captured=False) for i, a in enumerate(ids)}
    initial = None; unavailable = []
    for step in range(int(horizon / 10)):
        if predicted['ids']:
            if step == 0 and initial_families is not None:
                families = initial_families
            else:
                lower.plan(copy.deepcopy(predicted), fixed, sides=sides, references=references, diversify=diversify, eta=eta)
                families = lower.families
            plans, missing = choose_families(families, sides, predicted['ids'])
            unavailable.extend(dict(time=float(predicted.get('time', 0)), agent=a) for a in missing)
            if initial is None:
                initial = plans
            predicted, segments = advance_all(predicted, plans, lower.goals)
        else:
            segments = {}
        for a in ids:
            item = paths[a]; segment = segments.get(a)
            item['path'].append(segment['endpoint'] if segment else item['path'][-1].copy())
            item['durations'].append(segment['duration'] if segment else 0.)
            item['commands'].append(segment['command'] if segment else np.zeros(2))
            item['captured'] |= bool(segment and segment['captured'])
    for item in paths.values():
        for key in ('path', 'durations', 'commands'):
            item[key] = np.asarray(item[key])
    return initial or {}, paths, unavailable


class DirectionalPolicy:
    def __init__(self, geo, goals, configuration=None, *, lower=None):
        self.conf = {'method': 'P0', 'eta': 1., 'directional_budget': 16, 'horizon': 120., **(configuration or {})}
        self.method = self.conf.get('directional_method', self.conf['method'])
        self.geo = geo; self.goals = goals; self._baseline = None
        if self.method not in ('D1', 'D2', 'D3', 'D3_penalty', 'D4', 'D5'):
            conf = dict(self.conf)
            if self.method == 'L2HE':
                conf.update(method='L2', horizon=120., persistence='encounter')
            self._baseline = PriorityPolicy(geo, goals, conf)
            self.lower = self._baseline.lower
        else:
            if lower is None:
                from directional_lower import DirectionalLowerPlanner
                lower = DirectionalLowerPlanner(geo, goals, self.conf)
            self.lower = lower
        self.progress = ProgressTracker(goals)
        self.references = {}; self.previous_sides = {}; self.previous_priorities = {}; self.previous_commands = {}
        self.selected_sides = {}; self.selected_plans = {}; self.last_diagnostics = {}
        self.selected_references = {}; self.selected_families = {}

    def close(self):
        if self._baseline is not None:
            self._baseline.close()

    def _references(self, state, graph):
        active = {a for c in graph['components'] for a in c}
        released = sorted(set(self.references) - active)
        self.references = {a: ref for a, ref in self.references.items() if a in active}
        started = []
        for i, a in enumerate(state['ids']):
            if a in active and (a not in self.references or self.method == 'D1'):
                started.append(a)
                self.references[a] = dict(position=state['p'][i].copy(), heading=float(state['h'][i]),
                                          time=float(state.get('time', 0)), speed=float(state['v'][i]), activation=1.,
                                          encounter_id=f"{a}:{float(state.get('time', 0)):g}")
        return active, started, released

    def priority_policy(self, state):
        started = time.perf_counter(); snapshot = copy.deepcopy(state)
        ids = list(snapshot['ids']); t = float(snapshot.get('time', 0))
        if self._baseline is not None:
            p = self._baseline.priority_policy(snapshot)
            self.selected_plans = self._baseline.selected_plans
            self.selected_sides = {a: 0 for a in ids}
            self.selected_references = {}
            self.selected_families = {a: {'U': c} for a, c in self.selected_plans.items()}
            from diversity import summarize_joint_candidates
            joint_diversity = summarize_joint_candidates([self.selected_plans])
            joint_diversity['scope'] = 'selected_plan_only; copied baseline does not expose other counterfactual initial paths'
            joint_diversity['full_search_diversity_available'] = len(self._baseline.last_diagnostics.get('candidates', [])) == 1
            self.last_diagnostics = {**self._baseline.last_diagnostics, 'directional_method': self.method,
                                     'selected_sides': self.selected_sides.copy(), 'directional_baseline_delegate': True,
                                     'joint_diversity': joint_diversity, 'available_joint_diversity': dict(joint_diversity)}
            return p
        if not ids:
            self.selected_plans = {}; self.selected_sides = {}; self.references = {}
            self.selected_references = {}; self.selected_families = {}
            self.last_diagnostics = dict(candidates=[], selected_sides={}, no_fully_safe_candidate=False)
            return np.empty(0)
        features = self.progress.update(snapshot)
        risks, paths = reference_risks(snapshot, self.geo)
        graph = conflict_graph(snapshot, paths, features)
        for i, a in enumerate(ids):
            features[a].update(reference_risk=float(risks[i]), heading_deg=float(snapshot['h'][i]),
                               speed_mps=float(snapshot['v'][i]), global_value_s=float(self.lower.values[a](snapshot['p'][i])))
        if t < float(self.conf.get('search_after', 0)):
            graph = dict(nodes=ids, edges=[], components=[])
        active, activated, released = self._references(snapshot, graph)
        head_default, head_on_pairs = own_right_defaults(snapshot, graph)
        adaptive = self.method in ('D3', 'D3_penalty', 'D5')
        default = head_default if adaptive else {a: int(a in active) for a in ids}
        previous = {a: (self.previous_sides.get(a, default.get(a, 0)) if a not in activated else default.get(a, 0))
                    if a in active else 0 for a in ids}
        has_history = any(a in self.previous_sides and a not in activated for a in active)
        assignments, labels, budget_info = side_assignments(ids, graph['components'], previous, default,
                                                             self.conf['directional_budget'], adaptive)
        equal = np.ones(len(ids))
        activated_search = t >= float(self.conf.get('search_after', 0))
        base_priority = np.exp(np.minimum(.5 * risks, 50)) if self.method == 'D4' and activated_search else equal
        designs = []
        def add(p, s, label):
            if len(designs) < self.conf['directional_budget'] and not any(np.array_equal(p, item[0]) and s == item[1] for item in designs):
                designs.append((np.asarray(p, float).copy(), dict(s), label))
        if self.method == 'D5' and active:
            priority_vectors, priority_labels, _ = candidate_vectors(ids, graph['components'], risks,
                self.previous_priorities, max(16, len(ids) + 3), self.conf.get('kappa', 4.))
            old_p = np.array([self.previous_priorities.get(a, 1.) if a in active else 1. for a in ids])
            add(equal, {a: 0 for a in ids}, 'equal_unrestricted')
            add(old_p, previous, 'previous_assignment')
            # Reserve capacity for priorities even when multi-component side
            # designs fill the side-only budget. All nine pair sides fit at16.
            side_quota = min(9, max(2, self.conf['directional_budget'] - 4))
            for s, label in list(zip(assignments, labels))[:side_quota]:
                add(equal, s, 'equal_' + label)
            for i, (p, label) in enumerate(zip(priority_vectors, priority_labels)):
                add(p, default, label + '_default_side')
            for i, p in enumerate(priority_vectors):
                add(p, assignments[(i + 1) % len(assignments)], 'combined_' + str(i))
        else:
            for s, label in zip(assignments, labels):
                add(base_priority, s, label)
        # A single graph-free U call remains exact, with no costly rollout.
        if not active:
            designs = [(base_priority, {a: 0 for a in ids}, 'no_encounter')]
        nested = self.method == 'D5' and bool(active)
        diversify = self.method in ('D3', 'D5')
        references = copy.deepcopy(self.references)
        cache = {}; results = []; initials = []; diversities = []
        for p, sides, label in designs:
            key = tuple(p)
            if key not in cache:
                self.lower.plan(copy.deepcopy(snapshot), p, sides=None, references=references, diversify=diversify, eta=self.conf['eta'])
                cache[key] = (copy.deepcopy(self.lower.families), copy.deepcopy(getattr(self.lower, 'diversity', {})))
            families, diversity = cache[key]
            soft_chooser = None
            if self.method in ('D1', 'D2', 'D4') and hasattr(self.lower, 'choose_from_families'):
                soft_chooser = lambda actor_families, side: self.lower.choose_from_families(actor_families, side, self.conf['eta'])
            initial, unavailable = choose_families(families, sides, ids, soft_chooser)
            unavailable = [dict(time=t, agent=a) for a in unavailable]
            used_horizon = 60.
            if nested and not unavailable:
                initial, evaluated, unavailable = directional_rollout(self.lower, snapshot, p, sides, references,
                    float(self.conf['horizon']), self.conf['eta'], families)
                used_horizon = float(self.conf['horizon'])
            else:
                evaluated = initial
            metrics = evaluate_joint(evaluated, self.geo, self.lower.values, used_horizon, self.previous_commands)
            results.append(dict(label=label, priorities=dict(zip(ids, map(float, p))), sides=sides,
                metrics=metrics, selection_key=selection_key(metrics), assignment_available=not unavailable,
                unavailable_families=unavailable, nested=nested, evaluated_horizon_s=used_horizon))
            initials.append(initial); diversities.append(diversity)
        eligible = [i for i, r in enumerate(results) if r['assignment_available']]
        assert eligible, 'The unrestricted family must remain available'
        # Equal keys prefer own-right in head-on encounters, then deterministic order.
        tie = lambda i: sum(results[i]['sides'][a] != default.get(a, 0) for a in active)
        best = min(eligible, key=lambda i: (selection_key(results[i]['metrics']), tie(i), i))
        old_design = next((i for i in range(len(results)) if has_history and results[i]['sides'] == previous and
                    (self.method != 'D5' or all(abs(results[i]['priorities'][a] - self.previous_priorities.get(a, 1.)) < 1e-10 for a in active))), None)
        old = old_design if old_design in eligible else None
        preferred = next((i for i in eligible if results[i]['sides'] == default), None)
        selected = best; reason = 'minimum_joint_physical_objective'
        if self.method == 'D1':
            if preferred is not None and not results[preferred]['metrics']['any_violation']:
                selected = preferred; reason = 'instantaneous_right_convention'
            else:
                reason = 'safety_override' if preferred is not None else 'infeasibility_override'
        else:
            held = old if old is not None else (preferred if not adaptive else None)
            if held is not None and held != best:
                current, alternate = results[held]['metrics'], results[best]['metrics']
                clear = (safety_key(alternate) <= safety_key(current) and current['remaining_global_value_s'] - alternate['remaining_global_value_s'] >=
                         max(10., .05 * current['remaining_global_value_s']))
                if current['any_violation']:
                    reason = 'safety_override' if safety_key(alternate) < safety_key(current) else 'unsafe_reselection'
                elif clear:
                    reason = 'clear_improvement_override'
                else:
                    selected = held; reason = 'encounter_side_hold'
            elif old_design is not None and old is None:
                reason = 'infeasibility_override'
        if not active:
            reason = 'conflict_resolved' if released else 'no_encounter'
        chosen = results[selected]; p = designs[selected][0]
        self.selected_plans = initials[selected]; self.selected_sides = dict(chosen['sides'])
        self.selected_references = copy.deepcopy(references)
        self.selected_families = copy.deepcopy(cache[tuple(p)][0])
        switches = sum(self.previous_sides.get(a, 0) != self.selected_sides[a] for a in ids)
        reversals = sum(self.previous_sides.get(a, 0) * self.selected_sides[a] == -1 for a in ids)
        self.previous_sides = self.selected_sides.copy(); self.previous_priorities = dict(zip(ids, map(float, p)))
        self.previous_commands = {a: c['commands'][0].copy() for a, c in self.selected_plans.items()}
        budget_info.update(evaluated=len(results), lower_initial_priority_calls=len(cache), nested=nested,
                           joint_priority_direction_search=self.method == 'D5',
                           distinct_priority_designs=len(cache))
        if nested:
            budget_info['side_assignment_exhaustive'] = budget_info['exhaustive']
            budget_info['priority_side_cartesian_size'] = len(priority_vectors) * len(assignments)
            budget_info['exhaustive'] = bool(budget_info['side_assignment_exhaustive'] and
                len(results) == budget_info['priority_side_cartesian_size'])
        from diversity import summarize_joint_candidates
        joint_diversity = summarize_joint_candidates(initials)
        joint_diversity['scope'] = 'All evaluated initial designs, including diagnostic U substitutions for unavailable assignments'
        joint_diversity['physically_safe_joint_candidates'] = sum(not item['metrics']['any_violation'] for item in results)
        joint_diversity['available_physically_safe_joint_candidates'] = sum(not results[i]['metrics']['any_violation'] for i in eligible)
        available_joint_diversity = summarize_joint_candidates([initials[i] for i in eligible])
        available_joint_diversity['scope'] = 'Assignments remaining eligible after every requested family availability check, including rollout'
        available_joint_diversity['physically_safe_joint_candidates'] = sum(not results[i]['metrics']['any_violation'] for i in eligible)
        self.last_diagnostics = dict(time=t, graph=graph, features=features, candidates=results,
            selected_index=selected, best_index=best, selected_priorities=self.previous_priorities.copy(),
            selected_sides=self.selected_sides.copy(), reason=reason, directional_method=self.method,
            references=copy.deepcopy(references), reference_activated=activated, reference_released=released,
            head_on_pairs=head_on_pairs, directional_switches=int(switches), directional_reversals=int(reversals),
            diversity=diversities[selected], diversified_generation=diversify,
            joint_diversity=joint_diversity,
            available_joint_diversity=available_joint_diversity,
            no_fully_safe_candidate=all(results[i]['metrics']['any_violation'] for i in eligible),
            selected_unsafe=chosen['metrics']['any_violation'], unavailable_assignment_count=len(results)-len(eligible),
            budget=budget_info, policy_seconds=time.perf_counter()-started)
        return p.copy()

    __call__ = priority_policy
