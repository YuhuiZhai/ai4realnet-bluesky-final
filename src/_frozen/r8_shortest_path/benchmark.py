"""Immutable original-OD references, keyed independently of controller choice."""
import r8_boot
from r8_boot import ROOT, dump, sha
import hashlib, json, time, os
from pathlib import Path
import numpy as np
import bluesky as bs
from bluesky.tools.aero import vcas2tas
from core.tools import kwikqdrdist
from navigation_r8 import VisibilityGraph, VERSION, CAPTURE_SAMPLES, GUIDANCE_BUFFER_M

BENCHMARK_VERSION = VERSION + '_original_od_native_capture_v1'

def native_length(path, inverse):
    """Sum official distance over <=1km subdivisions of each projected segment."""
    total=0.
    for p,q in zip(path[:-1],path[1:]):
        steps=max(1,int(np.ceil(np.linalg.norm(q-p)/1000)))
        ll=inverse(np.linspace(p,q,steps+1))
        total+=float(np.sum(kwikqdrdist(ll[:-1,0],ll[:-1,1],ll[1:,0],ll[1:,1])[1]*1852))
    return total

def capture_targets(graph, goal, start, goal_ll, inverse, margin_m):
    theta=np.arange(CAPTURE_SAMPLES)*2*np.pi/CAPTURE_SAMPLES
    directions=np.vstack([np.c_[np.cos(theta),np.sin(theta)], graph.nodes-goal, start-goal])
    directions=directions/np.maximum(np.linalg.norm(directions,axis=1,keepdims=True),1e-12)
    # Official strict goal test, not an uncorrected 5km projected circle.
    lo=np.zeros(len(directions));hi=np.full(len(directions),margin_m*1.1)
    for _ in range(40):
        mid=(lo+hi)/2;ll=inverse(goal+directions*mid[:,None])
        d=kwikqdrdist(ll[:,0],ll[:,1],goal_ll[0],goal_ll[1])[1]*1852
        ok=d<margin_m-.01;lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    return np.vstack([goal,goal+directions*lo[:,None]])

def get_benchmarks(e):
    begun=time.perf_counter()
    active=getattr(e,'_r8_original_benchmark',None)
    if active is not None and active['signature']['scene_sha256']==e.scene_sha:
        return active,dict(cache_hit=True,seconds=time.perf_counter()-begun,key=active['key'])
    if e.clock()!=0:
        raise RuntimeError('Original-OD benchmark must first be constructed at flight reset')
    center=np.asarray(e.scene.center)
    scale=111120*np.array([1.,np.cos(np.radians(center[0]))])
    inverse=lambda p:np.asarray(p)/scale+center
    speeds={}
    for a in e.controlled:
        j=bs.traf.id2idx(a)
        speeds[a]=dict(nominal_speed_mps=float(bs.traf.tas[j]),
            maximum_speed_mps=float(vcas2tas(bs.traf.perf.vmax[j],bs.traf.alt[j])),
            maximum_cas_mps=float(bs.traf.perf.vmax[j]),altitude_m=float(bs.traf.alt[j]))
    signature=dict(version=BENCHMARK_VERSION,scene_sha256=e.scene_sha,
        capture_margin_m=float(e.base.distance_margin*1000),sim_dt_s=float(e.base.sim_dt),
        speed_controllable=bool(e.base.d_speed),speeds=speeds,buffer_m=0.)
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    folder=Path(os.environ.get('AIRSPACE_CACHE',str(ROOT/'benchmarks')));folder.mkdir(parents=True,exist_ok=True);file=folder/(key+'.json')
    if file.exists():
        cached=json.loads(file.read_text());assert cached['signature']==signature
        e._r8_original_benchmark=cached
        return cached,dict(cache_hit=True,seconds=time.perf_counter()-begun,key=key)
    graph=VisibilityGraph(e.geo.sector,e.geo.obstacle,0.)
    buffered=VisibilityGraph(e.geo.sector,e.geo.obstacle,GUIDANCE_BUFFER_M)
    aircraft={}
    for spec in e.scene.agents:
        a=spec.ac_id;start=e.project(spec.start);goal=e.project(spec.goal)
        targets=capture_targets(graph,goal,start,spec.goal,inverse,signature['capture_margin_m'])
        value=graph.goal_value(goal, radius=0., targets=targets)
        path,status=value.route(start)
        if float(kwikqdrdist(*spec.start,*spec.goal)[1]*1852)<signature['capture_margin_m'] and graph.valid(start):
            path=start[None].copy();status='already_arrived'
        inside=bool(shapely_contains(e.geo.obstacle,start))
        outside=not bool(shapely_covers(e.geo.sector,start))
        if inside:status='initially_inside_restricted_region';path=None
        elif outside:status='initially_outside_sector';path=None
        distance=native_length(path,inverse) if path is not None else None
        proj=float(np.linalg.norm(np.diff(path,axis=0),axis=1).sum()) if path is not None else None
        maximum=speeds[a]['maximum_speed_mps'];nominal=speeds[a]['nominal_speed_mps']
        reference_speed=maximum if signature['speed_controllable'] else nominal
        continuous=distance/reference_speed if distance is not None else None
        # Official clock advances by one native simulation tick before checking capture.
        tick=signature['sim_dt_s']
        reference=max(tick,float(np.ceil(continuous/tick-1e-12)*tick)) if continuous is not None else None
        bp,bs_status=buffered.goal_value(goal,targets=targets).route(start)
        aircraft[a]=dict(agent=a,status=status,benchmark_valid=distance is not None,
            original_start_ne_m=start.tolist(),original_goal_ne_m=goal.tolist(),
            direct_euclidean_od_distance_m=float(np.linalg.norm(goal-start)),
            direct_native_od_distance_m=float(kwikqdrdist(*spec.start,*spec.goal)[1]*1852),
            feasible_shortest_path_distance_m=distance,projected_shortest_path_distance_m=proj,
            reference_travel_time_s=reference,reference_continuous_time_s=continuous,
            maximum_speed_reference_time_s=reference if signature['speed_controllable'] else None,
            nominal_speed_reference_time_s=max(tick,float(np.ceil(distance/nominal/tick-1e-12)*tick)) if distance is not None else None,
            path_ne_m=path.tolist() if path is not None else None,
            buffered_path_ne_m=bp.tolist() if bp is not None else None,buffered_path_status=bs_status,
            initial_inside_buffer=not bool(buffered.valid(start)),
            endpoint_native_goal_distance_m=float(kwikqdrdist(*inverse(path[-1]),*spec.goal)[1]*1852) if path is not None else None,
            **speeds[a])
    result=dict(key=key,signature=signature,aircraft=aircraft,graph_audit=graph.audit,
        classification='Approximate feasible point-mass path, NOT a certified mathematical lower bound',
        limitations='Projected visibility optimization; sampled official capture region; ignores turning, acceleration, traffic and wind. Primary benchmark uses physical obstacles without navigation buffer.',
        construction_seconds=time.perf_counter()-begun)
    # Atomic unique temporary name permits paired workers to race harmlessly.
    tmp=file.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(file)
    e._r8_original_benchmark=result
    return result,dict(cache_hit=False,seconds=time.perf_counter()-begun,key=key)

def shapely_contains(poly,p):
    import shapely
    return shapely.contains(poly,shapely.Point(p))

def shapely_covers(poly,p):
    import shapely
    return shapely.covers(poly,shapely.Point(p))
