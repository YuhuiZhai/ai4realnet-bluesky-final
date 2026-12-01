"""Hard visibility-graph potential; sampled native arrival region, not a certificate."""
import r16_boot
import time,hashlib
import numpy as np
import shapely
from navigation_r8 import VisibilityGraph as OriginalGraph
from benchmark import capture_targets
from core.tools import kwikqdrdist

CLEARANCE=600.;VREF=150.;_GRAPHS={}
class VisibilityGraph(OriginalGraph):
    def visible(self,p,q):
        p,q=np.broadcast_arrays(np.asarray(p),np.asarray(q));lines=shapely.linestrings(np.stack([p,q],-2));shapely.prepare(self.free)
        return shapely.covers(self.free,lines)
class HardNavigation:
    def __init__(self,geo,goals,starts,center,goal_ll):
        begun=time.perf_counter();key=hashlib.sha256(geo.sector.wkb+geo.obstacle.wkb+str(CLEARANCE).encode()).hexdigest()
        if key not in _GRAPHS:_GRAPHS[key]=VisibilityGraph(geo.sector,geo.obstacle,CLEARANCE)
        self.graph=_GRAPHS[key];self.goals=goals;self.goal_ll=goal_ll;self.center=np.asarray(center);self.scale=111120*np.array([1.,np.cos(np.radians(self.center[0]))]);self.values={}
        for a,g in goals.items():
            targets=capture_targets(self.graph,g,starts[a],goal_ll[a],self.inverse,5000.)
            self.values[a]=self.graph.goal_value(g,radius=0.,targets=targets)
        self.build_seconds=time.perf_counter()-begun;self.reset()
    def inverse(self,p):return np.asarray(p)/self.scale+self.center
    def reset(self):self.cache={};self.hits=0;self.misses=0;self.query_seconds=0.
    def query(self,a,points):
        begun=time.perf_counter();x=np.asarray(points,float);flat=x.reshape(-1,2);keys=[(a,float(p[0]),float(p[1])) for p in flat];missing=list(dict.fromkeys(k for k in keys if k not in self.cache));self.hits+=len(keys)-len(missing);self.misses+=len(missing)
        if missing:
            pp=np.array([k[1:] for k in missing]);d,idx=self.values[a].connect(pp);ll=self.inverse(pp);captured=(kwikqdrdist(ll[:,0],ll[:,1],*self.goal_ll[a])[1]*1852<5000)&self.graph.valid(pp)
            for k,dist,i,cap in zip(missing,d,idx,captured):self.cache[k]=(0. if cap else float(dist),int(i),bool(cap))
        result=[self.cache[k] for k in keys];self.query_seconds+=time.perf_counter()-begun
        return np.array([r[0] for r in result]).reshape(x.shape[:-1]),np.array([r[1] for r in result]).reshape(x.shape[:-1])
    def route(self,a,p):
        d,_=self.query(a,np.asarray(p))
        if not np.isfinite(d):return None,'unreachable'
        if d==0:return np.asarray(p)[None],'arrived'
        return self.values[a].route(p)
    def direction(self,a,p):
        p=np.asarray(p,float);d,idx=self.query(a,p);shape=p.shape;flat=p.reshape(-1,2);ind=idx.ravel();out=np.zeros_like(flat);valid=np.isfinite(d.ravel())&(ind>=0)
        # GoalValue's augmented node array includes the arrival-region targets.
        nodes=self.values[a].nodes
        out[valid]=nodes[ind[valid]]-flat[valid];out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-12)
        return out.reshape(shape)
