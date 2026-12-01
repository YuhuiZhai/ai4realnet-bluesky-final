"""Exact-polygon visibility graph; no obstacle inflation or convex replacement."""
import r7_boot
import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from geometry import signed,occupancy,phi
from risk_controller import RiskGeometry

class VisibilityValue:
    def __init__(self,geo,goal,alpha=1.,weighted=True):
        self.geometry=geo;self.goal=np.asarray(goal);vertices=[]
        for poly in [geo.sector]+list(getattr(geo.obstacle,'geoms',[geo.obstacle])):
            vertices.extend(np.asarray(poly.exterior.coords)[:-1])
            for ring in poly.interiors:vertices.extend(np.asarray(ring.coords)[:-1])
        # Goal-capture boundary sampling, rather than forcing travel to its centre.
        angles=np.arange(48)*2*np.pi/48;targets=np.vstack([self.goal,self.goal+4999.9*np.c_[np.cos(angles),np.sin(angles)]])
        points=shapely.points(targets);valid=shapely.covers(geo.sector,points)&~shapely.contains(geo.obstacle,points);targets=targets[valid]
        if not len(targets):raise ValueError('Official capture region has no sampled free terminal; report instead of inventing a route')
        self.nodes=np.unique(np.round(np.vstack([vertices,targets]),6),axis=0);n=len(self.nodes)
        ii,jj=np.triu_indices(n,1);p=self.nodes[ii];q=self.nodes[jj];length=np.linalg.norm(p-q,axis=1)
        safe=geo.sector_safe(p,q)&(occupancy(p,q,geo.obstacle)<=1e-9)&(length>1e-8)
        # Segment endpoints at exact polygon vertices may touch boundaries; interiors are excluded.
        edge_cost=length[safe].copy()
        if weighted:
            samples=p[safe,None]+((np.arange(8)+.5)/8)[None,:,None]*(q[safe,None]-p[safe,None])
            edge_cost*=1+phi(geo.risk(samples),alpha).mean(1).sum(1)
        graph=csr_matrix((np.r_[edge_cost,edge_cost],(np.r_[ii[safe],jj[safe]],np.r_[jj[safe],ii[safe]])),shape=(n,n))
        terminal=np.flatnonzero(np.linalg.norm(self.nodes-self.goal,axis=1)<=5000+1e-6)
        self.distances,self.predecessor,_=dijkstra(graph,directed=False,indices=terminal,min_only=True,return_predecessors=True)
        self.finite=np.flatnonzero(np.isfinite(self.distances));self.tree=cKDTree(self.nodes[self.finite]);self.terminal=set(terminal)
        self.graph_audit=dict(nodes=n,edges=int(safe.sum()),disconnected_nodes=int((~np.isfinite(self.distances)).sum()),max_edge_obstacle_occupancy=float(occupancy(p[safe],q[safe],geo.obstacle).max(initial=0)),capture_samples=48,grid_spacing_m=None,weighted=weighted,alpha=alpha)
        self.connector_fallbacks=0
    def connectors(self,points):
        p=np.asarray(points).reshape(-1,2);k=min(12,len(self.finite));dist,ix=self.tree.query(p,k=k);ix=np.asarray(ix).reshape(len(p),k);dist=np.asarray(dist).reshape(len(p),k);idx=self.finite[ix]
        start=np.broadcast_to(p[:,None],(len(p),k,2));end=self.nodes[idx];inside=signed(p,self.geometry.obstacle)<0;outside=signed(p,self.geometry.sector,True)<0
        safe=self.geometry.sector_safe(start,end)&(occupancy(start,end,self.geometry.obstacle)<=1e-9)
        # Recovery uses nearest free visibility nodes, with distance penalty; physical planner still checks all segments.
        recovering=inside|outside;safe[recovering]=True
        cost=np.where(safe,dist+self.distances[idx],np.inf);bad=~np.isfinite(cost.min(1))
        if bad.any():
            # Expand connectors, never silently cross an obstacle from a safe state.
            for r in np.flatnonzero(bad):
                ends=self.nodes[self.finite];starts=np.broadcast_to(p[r],ends.shape);ok=self.geometry.sector_safe(starts,ends)&(occupancy(starts,ends,self.geometry.obstacle)<=1e-9)
                cc=np.where(ok,np.linalg.norm(ends-p[r],axis=1)+self.distances[self.finite],np.inf)
                if np.isfinite(cc).any():j=int(np.argmin(cc));idx[r,0]=self.finite[j];cost[r,0]=cc[j]
                else:
                    # Finite recovery heuristic for disconnected states, explicitly audited.
                    self.connector_fallbacks+=1;cost[r,0]=self.distances[idx[r,0]]+20*dist[r,0]
        return cost,idx
    def __call__(self,points):
        x=np.asarray(points);cost,idx=self.connectors(x);v=cost.min(1)/150;v[np.linalg.norm(x.reshape(-1,2)-self.goal,axis=1)<=5000+1e-7]=0;return v.reshape(x.shape[:-1])
    def route(self,start):
        cost,idx=self.connectors(np.asarray(start)[None]);node=int(idx[0,np.argmin(cost[0])]);path=[np.asarray(start),self.nodes[node]];seen=set()
        while node not in self.terminal:
            if node in seen or self.predecessor[node]<0:break
            seen.add(node);node=int(self.predecessor[node]);path.append(self.nodes[node])
        return np.asarray(path)

class GuidanceGeometry(RiskGeometry):
    def value(self,goal,alpha,form='shifted'):
        key=('visibility',tuple(goal),alpha)
        if key not in self.cache:self.cache[key]=VisibilityValue(self,goal,alpha=alpha)
        return self.cache[key]
