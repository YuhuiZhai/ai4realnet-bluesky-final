"""Hard-polygon visibility surrogate, extending R7's exact-free-space correction.

No penalized crossing connectors. Exact boundary vertices are never rounded.
Static visibility edges are shared across goals. Costs are geometric lengths.
This is a projected point-mass surrogate, NOT a certified physical lower bound.
"""
import r8_boot
import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from geometry import occupancy

VERSION = 'r8_visibility_v1'
GUIDANCE_BUFFER_M = 3000.
CAPTURE_SAMPLES = 96


class VisibilityGraph:
    def __init__(self, sector, obstacle, buffer_m=0.):
        self.sector = sector
        self.physical_obstacle = obstacle
        self.buffer_m = float(buffer_m)
        # Mitred offsets contain the requested clearance at convex corners.
        self.obstacle = obstacle.buffer(buffer_m, join_style=2) if buffer_m else obstacle
        if not self.sector.is_valid or not self.obstacle.is_valid:
            raise ValueError('Invalid official projected polygon geometry')
        self.free = self.sector.difference(self.obstacle)
        vertices = []
        for poly in getattr(self.free, 'geoms', [self.free]):
            if poly.geom_type != 'Polygon':
                continue
            vertices.extend(np.asarray(poly.exterior.coords)[:-1])
            for ring in poly.interiors:
                vertices.extend(np.asarray(ring.coords)[:-1])
        self.nodes = np.unique(np.asarray(vertices).reshape(-1, 2), axis=0)
        n = len(self.nodes)
        ii, jj = np.triu_indices(n, 1)
        p, q = self.nodes[ii], self.nodes[jj]
        length = np.linalg.norm(q-p, axis=1)
        ok = self.visible(p, q) & (length > 1e-7)
        self.ii, self.jj, self.weights = ii[ok], jj[ok], length[ok]
        self.audit = dict(vertices=n, edges=int(ok.sum()), buffer_m=buffer_m,
                          exact_free_space_vertices=True, rounded_vertices=False)

    def valid(self, p):
        pt = shapely.points(p)
        return shapely.covers(self.sector, pt) & ~shapely.contains(self.obstacle, pt)

    def visible(self, p, q):
        p, q = np.broadcast_arrays(p, q)
        lines = shapely.linestrings(np.stack([p, q], axis=-2))
        # Allow boundary touching but never positive obstacle-interior length.
        return (shapely.covers(self.sector, lines)
                & (occupancy(p, q, self.obstacle) * np.linalg.norm(q-p, axis=-1) < 1e-5)
                & self.valid(p) & self.valid(q))

    def goal_value(self, goal, radius=4999., targets=None):
        return GoalValue(self, goal, radius, targets)


class GoalValue:
    def __init__(self, graph, goal, radius, targets=None):
        self.graph, self.goal, self.radius = graph, np.asarray(goal), radius
        if targets is None:
            theta = np.arange(CAPTURE_SAMPLES)*2*np.pi/CAPTURE_SAMPLES
            targets = np.vstack([self.goal, self.goal + radius*np.c_[np.cos(theta), np.sin(theta)]])
        targets = np.asarray(targets)
        self.targets = targets[graph.valid(targets)]
        self.nodes = np.vstack([graph.nodes, self.targets])
        n, m = len(graph.nodes), len(self.targets)
        self.terminal_start = n
        if not m:
            self.distances = np.full(n, np.inf)
            self.predecessor = np.full(n, -9999)
            return
        p = np.broadcast_to(graph.nodes[:, None], (n, m, 2))
        q = np.broadcast_to(self.targets[None], (n, m, 2))
        visible = graph.visible(p, q)
        i, j = np.where(visible)
        # Zero graph edges are represented with tiny positive weights (CSR convention).
        w = np.maximum(np.linalg.norm(p-q, axis=-1)[visible], 1e-8)
        ii = np.r_[graph.ii, i]; jj = np.r_[graph.jj, n+j]
        weights = np.r_[graph.weights, w]
        sparse = csr_matrix((np.r_[weights, weights], (np.r_[ii,jj], np.r_[jj,ii])), shape=(n+m,n+m))
        self.distances, self.predecessor, _ = dijkstra(sparse, directed=False,
            indices=np.arange(n,n+m), min_only=True, return_predecessors=True)

    def connect(self, points):
        p = np.asarray(points).reshape(-1,2)
        cost = np.full(len(p), np.inf); chosen = np.full(len(p), -1, int)
        finite = np.flatnonzero(np.isfinite(self.distances))
        if not len(finite):
            return cost, chosen
        # Sort exact lower costs, then stop at the first visible candidate. This
        # is exhaustive branch-and-bound, not a nearest-k approximation.
        for start in range(0, len(p), 128):
            x=p[start:start+128]; ends=self.nodes[finite]
            delta=ends[None]-x[:,None]
            cand=np.linalg.norm(delta,axis=-1)+self.distances[finite][None]
            order=np.argsort(cand,axis=1,kind='stable')
            pending=np.flatnonzero(self.graph.valid(x))
            for offset in range(0,len(finite),4):
                if not len(pending):break
                ix=order[pending,offset:offset+4]
                ok=self.graph.visible(x[pending,None],ends[ix])
                any_ok=ok.any(1);row=pending[any_ok]
                winner=ix[any_ok,np.argmax(ok[any_ok],axis=1)]
                cost[start+row]=cand[row,winner];chosen[start+row]=finite[winner]
                pending=pending[~any_ok]
        return cost, chosen

    def distance(self, points):
        x=np.asarray(points)
        captured=(np.linalg.norm(x.reshape(-1,2)-self.goal,axis=1)<=self.radius) & self.graph.valid(x.reshape(-1,2))
        result=np.zeros(x.reshape(-1,2).shape[0])
        if (~captured).any():result[~captured]=self.connect(x.reshape(-1,2)[~captured])[0]
        return result.reshape(x.shape[:-1])

    def route(self, start):
        start=np.asarray(start)
        if np.linalg.norm(start-self.goal)<=self.radius and self.graph.valid(start):
            return start[None].copy(), 'already_arrived'
        cost, idx = self.connect(start)
        if not np.isfinite(cost[0]):
            status='invalid_start' if not self.graph.valid(start) else 'unreachable_or_no_sampled_terminal'
            return None, status
        node=int(idx[0]); path=[start.copy(),self.nodes[node].copy()]; seen=set()
        while node<self.terminal_start:
            if node in seen or self.predecessor[node]<0:
                raise RuntimeError('Broken visibility predecessor chain')
            seen.add(node);node=int(self.predecessor[node]);path.append(self.nodes[node].copy())
        path=np.asarray(path)
        path=path[np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-7]]
        if len(path)>1 and not self.graph.visible(path[:-1],path[1:]).all():
            raise RuntimeError('Reference route failed geometric verification')
        return path, 'valid'


class RouteGuide:
    """Retain route topology; advance only to a visible downstream waypoint."""
    def __init__(self, buffered, exact):
        self.buffered, self.exact = buffered, exact
        self.path=None;self.value=buffered;self.status='uninitialized'
        self.replans=0;self.reduced_buffer=0;self.unreachable=0

    def update(self, p):
        upgrade=self.value is self.exact and self.buffered.graph.valid(p)
        if self.path is not None and self.value.graph.valid(p) and not upgrade:
            # The previous aircraft position is a connector, never a waypoint.
            visible=np.flatnonzero(self.value.graph.visible(p,self.path[1:]))+1
            if len(visible):
                j=int(visible[-1])
                self.path=np.vstack([p,self.path[j:]])
                return
        self.replans+=1
        self.path,self.status=self.buffered.route(p);self.value=self.buffered
        if self.path is None:
            self.path,status=self.exact.route(p);self.value=self.exact
            if self.path is not None:
                self.status='reduced_buffer_recovery';self.reduced_buffer+=1
            else:
                self.status=status;self.unreachable+=1

    def direction(self, points):
        x=np.asarray(points);p=x.reshape(-1,2);result=np.zeros_like(p)
        for i,pos in enumerate(p):
            if self.path is not None:
                ok=np.flatnonzero(self.value.graph.visible(pos,self.path[1:]))+1
                if len(ok):
                    result[i]=self.path[ok[-1]]-pos
                    if np.linalg.norm(result[i])>1e-6:continue
            path,_=self.value.route(pos)
            if path is not None and len(path)>1:
                result[i]=path[1]-pos
            # No invented crossing direction: zero invokes explicit legacy recovery.
        return (result/np.maximum(np.linalg.norm(result,axis=1,keepdims=True),1e-9)).reshape(x.shape)
