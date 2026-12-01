"""Explicit-priority, snapshot-synchronous access to the frozen lower planner."""
import numpy as np
from common import BASE
from priority import PriorityPlanner, sensitivity
from fixed_kernel import FixedAlphaPriorityPlanner


class LowerPlanner:
    def __init__(self, geo, goals, configuration=None):
        self.geo=geo;self.goals=goals;self.conf={**BASE,**(configuration or {})}
        kernel=FixedAlphaPriorityPlanner if self.conf['alpha']==1 and self.conf['library']=='beam' else PriorityPlanner
        self.planner=kernel(geo,goals,self.conf)
        self.values={name:values[1] for name,values in self.planner.values.items()}
        self.last_fallbacks={};self.last_forecasts={}

    def plan(self, state, priorities):
        """Plan all active aircraft from the same state and explicit priorities.

        priorities is either a positive vector aligned with state['ids'], or a
        mapping keyed by aircraft ID. No risk-derived priority is recomputed.
        """
        ids=list(state['ids'])
        p=np.asarray([priorities[a] for a in ids] if hasattr(priorities,'keys') else priorities,dtype=float)
        if p.shape!=(len(ids),) or not np.isfinite(p).all() or np.any(p<=0):
            raise ValueError('Priorities must be finite, positive, and aligned with active aircraft')
        planner=self.planner
        planner.ids=ids;planner.priorities=p.copy();planner.log_priority=np.log(p)
        planner.priority_clipped=np.zeros(len(ids),dtype=bool)
        planner.weights=sensitivity(planner.log_priority)
        self.priorities=planner.priorities;self.weights=planner.weights
        selected={};self.last_fallbacks={};self.last_forecasts={}
        for own,aircraft in enumerate(ids):
            candidates,forecast=planner.candidates(state,own)
            chosen,fallback=planner.select(candidates)
            selected[aircraft]=candidates[chosen]
            self.last_fallbacks[aircraft]=fallback;self.last_forecasts[aircraft]=forecast
        return selected
