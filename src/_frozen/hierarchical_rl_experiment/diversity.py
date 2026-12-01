"""Observed trajectory diversity, separate from joint safety evaluation.

Paths are compared at the union of their piecewise-linear breakpoints, with
captured paths held at their terminal point for geometric comparison only.
One metre is the meaningful spatial-distinctness threshold. Local feasibility
uses unchanged lower forecast separation and static occupancy; it is not a
certificate that an arbitrary combination of families is jointly safe.
"""
import numpy as np
from geometry import D

SPATIAL_TOLERANCE_M = 1.

def _sample(plan, times):
    t=np.r_[0.,np.cumsum(np.asarray(plan['durations'],float))]
    points=np.asarray(plan['path'],float)
    unique,indices=np.unique(t,return_index=True)
    return np.column_stack([np.interp(times,unique,points[indices,k]) for k in range(2)])

def _distinct(distance, tolerance):
    representatives=[]
    for i in range(len(distance)):
        if not any(distance[i,j]<=tolerance for j in representatives):representatives.append(i)
    return representatives

def _distance_matrix(plans):
    if not plans:return np.empty((0,0))
    times=np.unique(np.concatenate([np.r_[0.,np.cumsum(p['durations'])] for p in plans]))
    samples=np.stack([_sample(p,times) for p in plans])
    return np.linalg.norm(samples[:,None]-samples[None,:],axis=-1).max(axis=-1)

def summarize_families(families,state=None):
    aircraft={}
    for name,group in families.items():
        labels=list(group);plans=[group[k] for k in labels]
        assert plans
        distance=_distance_matrix(plans)
        representatives=_distinct(distance,SPATIAL_TOLERANCE_M)
        commands=np.asarray([p['commands'][0] for p in plans],float)
        command_distance=np.max(np.abs(commands[:,None]-commands[None,:]),axis=-1)
        feasible=[i for i,p in enumerate(plans) if p.get('family_available',True)
                  and p['outside']<=1e-7 and p['restricted']<=1e-7 and p['min_separation']>=D-1e-6]
        available=[i for i,p in enumerate(plans) if p.get('family_available',True)]
        lr='L' in group and 'R' in group
        lr_available=lr and group['L'].get('family_available',True) and group['R'].get('family_available',True)
        aircraft[name]=dict(family_candidates=len(plans),available_family_count=sum(p.get('family_available',True) for p in plans),
            distinct_family_paths=len(representatives),distinct_family_first_commands=len(_distinct(command_distance,1e-9)),
            family_first_commands_differ=bool(command_distance.max()>1e-9),
            available_distinct_family_paths=len(_distinct(distance[np.ix_(available,available)],SPATIAL_TOLERANCE_M)) if available else 0,
            available_distinct_family_first_commands=len(_distinct(command_distance[np.ix_(available,available)],1e-9)) if available else 0,
            available_family_first_commands_differ=bool(command_distance[np.ix_(available,available)].max()>1e-9) if available else False,
            maximum_family_spatial_separation_m=float(distance.max()),physically_feasible_families=len(feasible),
            distinct_locally_feasible_paths=len(_distinct(distance[np.ix_(feasible,feasible)],SPATIAL_TOLERANCE_M)) if feasible else 0,
            left_right_available=bool(lr_available),
            left_right_paths_identical=bool(distance[labels.index('L'),labels.index('R')]<=SPATIAL_TOLERANCE_M) if lr else False)
    rows=list(aircraft.values())
    system=dict(aircraft_with_distinct_first_commands=sum(r['family_first_commands_differ'] for r in rows),
                any_distinct_family_first_commands=any(r['family_first_commands_differ'] for r in rows),
                any_available_distinct_family_first_commands=any(r['available_family_first_commands_differ'] for r in rows),
                maximum_family_spatial_separation_m=max((r['maximum_family_spatial_separation_m'] for r in rows),default=0.),
                total_distinct_family_paths=sum(r['distinct_family_paths'] for r in rows),
                total_locally_feasible_families=sum(r['physically_feasible_families'] for r in rows))
    return dict(aircraft=aircraft,system=system,spatial_tolerance_m=SPATIAL_TOLERANCE_M,
                feasibility_scope='Individual lower forecast and exact static occupancy; joint feasibility is recorded by the upper evaluator')

def summarize_joint_candidates(candidates):
    """Count actual complete joint initial-plan designs, including priority changes."""
    if not candidates:return dict(evaluated=0,distinct_joint_paths=0,distinct_joint_first_commands=0,first_commands_differ=False,maximum_spatial_separation_m=0.)
    ids=list(candidates[0]);assert all(set(c)==set(ids) for c in candidates)
    all_plans=[c[a] for c in candidates for a in ids]
    times=np.unique(np.concatenate([np.r_[0.,np.cumsum(p['durations'])] for p in all_plans]))
    samples=np.array([[_sample(c[a],times) for a in ids] for c in candidates])
    distance=np.linalg.norm(samples[:,None]-samples[None,:],axis=-1).max(axis=(-1,-2))
    commands=np.array([[c[a]['commands'][0] for a in ids] for c in candidates])
    command_distance=np.abs(commands[:,None]-commands[None,:]).max(axis=(-1,-2))
    return dict(evaluated=len(candidates),distinct_joint_paths=len(_distinct(distance,SPATIAL_TOLERANCE_M)),
                distinct_joint_first_commands=len(_distinct(command_distance,1e-9)),
                first_commands_differ=bool(command_distance.max()>1e-9),maximum_spatial_separation_m=float(distance.max()),
                spatial_tolerance_m=SPATIAL_TOLERANCE_M)
