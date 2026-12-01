"""Deterministic, replaceable priority_policy(state) -> positive vector.

All inputs are observed states. Candidate evaluation uses simultaneous selected
trajectories, never each planner's traffic forecasts. No simulator access occurs
in this module or motion.py. State, graph, candidates and outcomes are logged by
the runner to support later imitation/RL experiments; no learning occurs here.
"""
from itertools import combinations, product
import time
import numpy as np
from geometry import D
from priority import reference_risks
from lower import LowerPlanner
from motion import rollout
from joint import evaluate_joint, safety_key, selection_key


class ProgressTracker:
    """Past-only deadlock proxy: <500m best-distance gain/120s, sustained60s."""
    def __init__(self, goals):
        self.goals = goals
        self.history = {}
        self.insufficient_since = {}

    def update(self, state):
        t = float(state.get('time', 0))
        features = {}
        for i, a in enumerate(state['ids']):
            distance = float(np.linalg.norm(state['p'][i] - self.goals[a]))
            history = self.history.setdefault(a, [])
            best = min(distance, history[-1][1] if history else distance)
            if not history or history[-1][0] != t:
                history.append((t, best))
            old = next((b for s, b in reversed(history) if s <= t - 120 + 1e-7), None)
            gain = None if old is None else old - best
            insufficient = gain is not None and gain < 500
            if insufficient:
                self.insufficient_since.setdefault(a, t)
            else:
                self.insufficient_since.pop(a, None)
            stagnant = insufficient and t - self.insufficient_since[a] >= 60 - 1e-7
            features[a] = dict(destination_distance_m=distance, best_distance_m=best,
                               best_gain_120s_m=gain, insufficient_progress=bool(insufficient),
                               stagnant=bool(stagnant), stagnant_since=self.insufficient_since.get(a))
        return features


def conflict_graph(state, references, features):
    ids = list(state['ids'])
    edges = []
    adjacency = {a: set() for a in ids}
    for i, j in combinations(range(len(ids)), 2):
        relative = references[i, :-1] - references[j, :-1]
        motion = np.diff(references[i], axis=0) - np.diff(references[j], axis=0)
        fraction = np.clip(-(relative * motion).sum(1) / np.maximum((motion * motion).sum(1), 1e-12), 0, 1)
        minimum = float(np.linalg.norm(relative + fraction[:, None] * motion, axis=1).min())
        distance = float(np.linalg.norm(state['p'][i] - state['p'][j]))
        stalled = bool(features[ids[i]]['stagnant'] and features[ids[j]]['stagnant'] and distance < 3 * D)
        if minimum < 1.5 * D or stalled:
            edges.append(dict(ids=[ids[i], ids[j]], reference_min_separation_m=minimum,
                              current_distance_m=distance, reference_conflict=minimum < 1.5 * D,
                              persistent_stagnation=stalled))
            adjacency[ids[i]].add(ids[j]); adjacency[ids[j]].add(ids[i])
    components, seen = [], set()
    for a in ids:
        if a in seen or not adjacency[a]:
            continue
        stack, component = [a], []
        while stack:
            b = stack.pop()
            if b in seen:
                continue
            seen.add(b); component.append(b); stack.extend(sorted(adjacency[b] - seen, reverse=True))
        components.append(sorted(component))
    return dict(nodes=ids, edges=edges, components=components)


def candidate_vectors(ids, components, risks, previous, budget=16, kappa=4.):
    """Bounded combined-component designs, with complete joint scoring later.

    Enumerate the small Cartesian product only when it fits the budget. Otherwise
    include equal, previous, every one-high assignment, risk, then deterministic
    balanced combinations. All candidates span the entire active system.
    """
    if budget < len(ids) + 3:
        raise ValueError('Budget must cover equal, previous, risk and every one-high design')
    index = {a: i for i, a in enumerate(ids)}
    conflict_ids = {a for component in components for a in component}
    vectors, labels = [], []
    def add(p, label):
        p = np.asarray(p, float)
        if not any(np.array_equal(p, old) for old in vectors) and len(vectors) < budget:
            vectors.append(p); labels.append(label)
    equal = np.ones(len(ids))
    prior = np.array([previous.get(a, 1.) if a in conflict_ids else 1. for a in ids])
    local = []
    for component in components:
        choices = [np.ones(len(component))]
        for i in range(len(component)):
            p = np.ones(len(component)); p[i] = kappa; choices.append(p)
        if len(component) >= 3:
            choices += [np.exp(np.minimum(.5 * np.array([risks[index[a]] for a in component]), 50)),
                        np.array([previous.get(a, 1.) for a in component])]
        local.append(choices)
    add(equal, 'equal')
    add(prior, 'previous')
    count = int(np.prod([len(c) for c in local], dtype=object)) if local else 1
    exhaustive = count <= budget - len(vectors) + 1
    if exhaustive:
        for k, combination in enumerate(product(*local)):
            p = equal.copy()
            for component, assignment in zip(components, combination):
                p[[index[a] for a in component]] = assignment
            add(p, f'combined_{k}')
    else:
        for component in components:
            for a in component:
                p = equal.copy(); p[index[a]] = kappa; add(p, f'high_{a}')
        p = equal.copy()
        for component in components:
            if len(component) >= 3:
                ix = [index[a] for a in component]; p[ix] = np.exp(np.minimum(.5 * risks[ix], 50))
        add(p, 'risk_components')
        for k in range(budget):
            p = equal.copy()
            for component, choices in zip(components, local):
                assignment = choices[1 + k % (len(choices) - 1)]
                p[[index[a] for a in component]] = assignment
            add(p, f'balanced_{k}')
    return vectors, labels, dict(budget=budget, cartesian_size=count, evaluated=len(vectors),
                                 exhaustive=exhaustive, combined_effects=True)


class PriorityPolicy:
    def __init__(self, geo, goals, configuration=None):
        self.conf = {'method':'P0', 'horizon':120, 'persistence':10, 'budget':16, **(configuration or {})}
        self.geo = geo; self.goals = goals
        self.lower = LowerPlanner(geo, goals, self.conf)
        self.progress = ProgressTracker(goals)
        self.previous = {}; self.previous_commands = {}; self.last_change = -np.inf
        self.selected_plans = {}; self.last_diagnostics = {}
        self._parallel = None

    def close(self):
        if self._parallel is not None:
            self._parallel.close(); self._parallel = None

    def priority_policy(self, state):
        started = time.perf_counter()
        ids = list(state['ids']); t = float(state.get('time', 0))
        features = self.progress.update(state)
        risks, references = reference_risks(state, self.geo)
        graph = conflict_graph(state, references, features)
        for i, a in enumerate(ids):
            features[a].update(reference_risk=float(risks[i]), heading_deg=float(state['h'][i]),
                               speed_mps=float(state['v'][i]), global_value_s=float(self.lower.values[a](state['p'][i])))
        method = self.conf['method']; horizon = float(self.conf['horizon'])
        if t < self.conf.get('search_after', 0):
            method = 'P0'
        if method == 'P0':
            vectors, labels = [np.ones(len(ids))], ['equal']
        elif method == 'PR':
            vectors, labels = [np.exp(np.minimum(.5 * risks, 50))], ['instantaneous_risk']
        elif method == 'manual':
            manual = self.conf['manual']
            active = t >= self.conf['activation'] and all(a in ids for a in manual)
            vectors, labels = [np.array([manual.get(a, 1.) if active else 1. for a in ids])], ['manual' if active else 'equal']
        else:
            vectors, labels, budget_info = candidate_vectors(ids, graph['components'], risks, self.previous,
                                                              self.conf['budget'], self.conf.get('kappa', 4.))
        if method in ['P0', 'PR', 'manual']:
            budget_info = dict(evaluated=1, budget=1, combined_effects=True)
        results, initial_plans = [], []
        nested = method in ['L2', 'L2-H'] and len(vectors) > 1
        workers = int(self.conf.get('execution_workers', 1))
        parallel_results = None
        if workers > 1 and len(vectors) > 1:
            from parallel_eval import ParallelEvaluator
            if self._parallel is None:
                self._parallel = ParallelEvaluator(self.geo, self.goals, self.conf, workers=workers)
            parallel_results = self._parallel.evaluate_many(state, vectors, horizon, self.previous_commands, nested=nested)
        for candidate_index, (p, label) in enumerate(zip(vectors, labels)):
            candidate_started = time.perf_counter()
            # Without an allocation choice, evaluate one existing plan; nested
            # simulation cannot change the selected priority vector.
            if parallel_results is not None:
                evaluated = parallel_results[candidate_index]
                initial, metrics = evaluated['initial_plans'], evaluated['metrics']
                evaluation_seconds = evaluated['evaluation_seconds']
            elif nested:
                initial, plans = rollout(self.lower, state, p, horizon)
                used_horizon = horizon
            else:
                initial = plans = self.lower.plan(state, p); used_horizon = 60.
            if parallel_results is None:
                metrics = evaluate_joint(plans, self.geo, self.lower.values, used_horizon, self.previous_commands)
                evaluation_seconds = time.perf_counter()-candidate_started
            initial_plans.append(initial)
            results.append(dict(label=label, priorities=dict(zip(ids, map(float, p))), metrics=metrics,
                                selection_key=selection_key(metrics), nested=nested,
                                evaluation_seconds=evaluation_seconds))
        best = min(range(len(results)), key=lambda i: (selection_key(results[i]['metrics']), i))
        selected = best; reason = 'minimum_joint_objective'
        conflict_ids = {a for component in graph['components'] for a in component}
        current = np.array([self.previous.get(a, 1.) if a in conflict_ids else 1. for a in ids])
        old = next((i for i, p in enumerate(vectors) if np.array_equal(p, current)), None)
        persistence = self.conf['persistence']
        if method in ['L1', 'L2', 'L2-H'] and old is not None and selected != old:
            old_metric, best_metric = results[old]['metrics'], results[best]['metrics']
            safer = safety_key(best_metric) < safety_key(old_metric)
            unsafe = old_metric['any_violation']
            if unsafe:
                reason = 'safety_override' if safer else 'unsafe_reselection'
            elif persistence == 'encounter':
                substantial = (safety_key(best_metric) <= safety_key(old_metric) and
                               old_metric['remaining_global_value_s'] - best_metric['remaining_global_value_s'] >=
                               max(10., .05 * old_metric['remaining_global_value_s']))
                if graph['components'] and not substantial:
                    selected = old; reason = 'encounter_hold'
                else:
                    reason = 'substantial_improvement' if substantial else 'conflict_resolved'
            elif t - self.last_change < float(persistence):
                selected = old; reason = 'minimum_duration_hold'
        p = vectors[selected]
        changed = bool(self.previous and any(abs(self.previous.get(a, 1.) - p[i]) > 1e-10 for i, a in enumerate(ids)))
        if not self.previous or changed:
            self.last_change = t
        self.previous = dict(zip(ids, map(float, p)))
        self.selected_plans = initial_plans[selected]
        self.previous_commands = {a: c['commands'][0].copy() for a, c in self.selected_plans.items()}
        chosen_metrics = results[selected]['metrics']
        self.last_diagnostics = dict(time=t, graph=graph, features=features, candidates=results,
            selected_index=selected, best_index=best, selected_priorities=self.previous.copy(),
            reason=reason, changed=changed, no_fully_safe_candidate=all(r['metrics']['any_violation'] for r in results),
            selected_unsafe=chosen_metrics['any_violation'], budget=budget_info,
            execution_workers=workers, parallel_evaluation=parallel_results is not None,
            policy_seconds=time.perf_counter()-started)
        return p.copy()

    __call__ = priority_policy
