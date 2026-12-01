"""Exact polygon risk, geometry-checked graph edges, Dijkstra and interpolation."""
import time
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

D=9260.;BO=3000.;BB=5000.;BC=.5*D;V0=150.

def phi(e,alpha,form='shifted'):
    e=np.maximum(e,0)
    return np.expm1(alpha*np.log1p(e))/alpha if form=='shifted' else e**alpha

def signed(points,polygon,inside_positive=False):
    if polygon.is_empty:return np.full(np.asarray(points).shape[:-1],np.inf)
    p=shapely.points(points);distance=shapely.distance(p,polygon.boundary)
    interior=shapely.contains(polygon,p)
    return np.where(interior==inside_positive,distance,-distance)

def occupancy(p0,p1,polygon):
    """Exact intersection-length fraction for straight forecast segments."""
    shape=np.asarray(p0).shape[:-1]
    if polygon.is_empty:return np.zeros(shape)
    lines=shapely.linestrings(np.stack([p0,p1],axis=-2))
    length=np.linalg.norm(p1-p0,axis=-1)
    inside=shapely.contains_properly(polygon,lines)
    partial=(~inside)&(length>1e-9)&shapely.intersects(polygon,lines)
    result=inside.astype(float)
    if np.any(partial):
        clipped=shapely.intersection(lines[partial],polygon)
        interior=shapely.length(clipped)-shapely.length(shapely.intersection(clipped,polygon.boundary))
        result[partial]=np.clip(interior/length[partial],0,1)
    stationary=length<=1e-9
    if stationary.any():result[stationary]=shapely.contains(polygon,shapely.points(p0[stationary]))
    return result

class Geometry:
    def __init__(self,sector,obstacles,resolution=2000):
        self.sector=shapely.Polygon(sector) if not hasattr(sector,'geom_type') else sector
        self.obstacle=shapely.union_all([shapely.Polygon(o) if not hasattr(o,'geom_type') else o for o in obstacles])
        assert self.sector.is_valid and self.obstacle.is_valid
        shapely.prepare(self.sector);shapely.prepare(self.obstacle)
        self.resolution=resolution;self.cache={};self.graphs={};self.graph_seconds=0.;self.value_seconds=0.
    def risk(self,points):
        return np.stack([np.maximum(0,1-signed(points,self.obstacle)/BO),np.maximum(0,1-signed(points,self.sector,True)/BB)],axis=-1)
    def sector_safe(self,p0,p1):
        return shapely.covers(self.sector,shapely.linestrings(np.stack([p0,p1],axis=-2)))
    def build_grid(self):
        if hasattr(self,'nodes'):return
        started=time.perf_counter();r=self.resolution
        lo=np.floor(np.array(self.sector.bounds[:2])/r)*r;hi=np.ceil(np.array(self.sector.bounds[2:])/r)*r
        self.axes=[np.arange(lo[i],hi[i]+r*.5,r) for i in range(2)]
        a,b=np.meshgrid(*self.axes,indexing='ij');self.grid=np.stack([a,b],-1);self.shape=a.shape
        self.valid=shapely.covers(self.sector,shapely.points(self.grid))
        self.nodes=self.grid[self.valid];self.index=np.full(self.shape,-1,dtype=int);self.index[self.valid]=np.arange(len(self.nodes))
        self.tree=cKDTree(self.nodes);src=[];dst=[]
        for di,dj in [(1,0),(0,1),(1,1),(1,-1)]:
            ii,jj=np.where(self.valid);ni=ii+di;nj=jj+dj
            keep=(ni>=0)&(ni<self.shape[0])&(nj>=0)&(nj<self.shape[1]);ii=ii[keep];jj=jj[keep];ni=ni[keep];nj=nj[keep]
            keep=self.valid[ni,nj];ii=ii[keep];jj=jj[keep];ni=ni[keep];nj=nj[keep]
            u=self.index[ii,jj];v=self.index[ni,nj]
            safe=self.sector_safe(self.nodes[u],self.nodes[v]);src.extend(u[safe]);dst.extend(v[safe])
        self.u=np.array(src);self.v=np.array(dst);p=self.nodes[self.u];q=self.nodes[self.v]
        self.length=np.linalg.norm(q-p,axis=1)
        # Eight midpoint samples plus an exact geometric interior-length floor.
        t=(np.arange(8)+.5)/8
        self.edge_risk=self.risk(p[:,None]+t[None,:,None]*(q-p)[:,None])
        self.edge_inside=occupancy(p,q,self.obstacle)
        self.graph_seconds+=time.perf_counter()-started
    def graph(self,alpha,form='shifted'):
        self.build_grid();key=(alpha,form)
        if key not in self.graphs:
            started=time.perf_counter();risk=phi(self.edge_risk,alpha,form).mean(axis=1)
            # Thin intersections cannot disappear between quadrature points.
            risk[:,0]=np.maximum(risk[:,0],self.edge_inside*phi(1.,alpha,form))
            cost=self.length*(1+risk.sum(axis=1))
            self.graphs[key]=coo_matrix((np.r_[cost,cost],(np.r_[self.u,self.v],np.r_[self.v,self.u])),shape=(len(self.nodes),)*2).tocsr()
            self.graph_seconds+=time.perf_counter()-started
        return self.graphs[key]
    def value(self,goal,alpha,form='shifted'):
        key=(tuple(goal),alpha,form)
        if key in self.cache:return self.cache[key]
        graph=self.graph(alpha,form);started=time.perf_counter()
        terminal=np.flatnonzero(np.linalg.norm(self.nodes-goal,axis=1)<=5000.)
        assert len(terminal),'No capture-region grid node'
        distances,predecessor,sources=dijkstra(graph,directed=False,indices=terminal,min_only=True,return_predecessors=True)
        assert np.isfinite(distances).all(),'Disconnected sector grid: report instead of inventing a connection'
        grid=np.full(self.shape,np.nan);grid[self.valid]=distances
        value=Value(self,goal,alpha,form,distances,grid,predecessor,terminal)
        self.cache[key]=value;self.value_seconds+=time.perf_counter()-started
        return value

class Value:
    def __init__(self,geometry,goal,alpha,form,distances,grid,predecessor,terminal):
        self.geometry=geometry;self.goal=np.asarray(goal);self.alpha=alpha;self.form=form
        self.distances=distances;self.grid=grid;self.predecessor=predecessor;self.terminal=set(terminal)
    def __call__(self,points):
        points=np.asarray(points);shape=points.shape[:-1];p=points.reshape(-1,2);g=self.geometry
        cell=(p-np.array([x[0] for x in g.axes]))/g.resolution
        ij=np.floor(cell).astype(int);ij=np.clip(ij,[0,0],np.array(g.shape)-2);f=np.clip(cell-ij,0,1)
        vs=np.stack([self.grid[ij[:,0]+di,ij[:,1]+dj] for di,dj in [(0,0),(1,0),(0,1),(1,1)]],1)
        weights=np.stack([(1-f[:,0])*(1-f[:,1]),f[:,0]*(1-f[:,1]),(1-f[:,0])*f[:,1],f[:,0]*f[:,1]],1)
        ok=np.isfinite(vs).all(axis=1);v=np.empty(len(p));v[ok]=(vs[ok]*weights[ok]).sum(1)
        # Boundary cells: interpolate visible local graph-node continuations, never cross an exterior notch.
        if (~ok).any():
            dist,idx=g.tree.query(p[~ok],k=8);end=g.nodes[idx];start=np.broadcast_to(p[~ok,None],end.shape)
            safe=g.sector_safe(start,end);cost=dist*(1+phi(g.risk((start+end)/2),self.alpha,self.form).sum(-1))+self.distances[idx]
            cost=np.where(safe,cost,np.inf);best=cost.min(1)
            # Outside-sector recovery states have no contained connector; finite conservative terminal guides inward.
            missing=~np.isfinite(best)
            if missing.any():best[missing]=self.distances[idx[missing,0]]+dist[missing,0]*(1+phi(g.risk(p[~ok][missing]),self.alpha,self.form).sum(-1))
            v[~ok]=best
        # Circle-entry arithmetic can leave a captured point a few ulps outside.
        v[np.linalg.norm(p-self.goal,axis=1)<=5000.+1e-7]=0
        return (v/V0).reshape(shape)
    def route(self,start):
        g=self.geometry;dist,indices=g.tree.query(start,k=16);safe=g.sector_safe(np.broadcast_to(start,(16,2)),g.nodes[indices])
        candidates=np.where(safe,self.distances[indices]+dist,np.inf);idx=int(indices[np.argmin(candidates)])
        points=[np.asarray(start),g.nodes[idx]];seen=set()
        while idx not in self.terminal:
            assert idx not in seen and self.predecessor[idx]>=0
            seen.add(idx);idx=int(self.predecessor[idx]);points.append(g.nodes[idx])
        return np.array(points)
