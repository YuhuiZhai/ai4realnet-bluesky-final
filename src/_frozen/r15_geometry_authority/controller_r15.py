"""R10 field/search with parameter-independent swept geometric admissibility."""
import r15_boot
import copy,inspect,textwrap
import numpy as np
import shapely
from shapely.ops import nearest_points
from controller_r10 import R10Mixin,R10SA,R10MA,decode
from horizon_controller import HorizonMixin
from environment_r15 import AuditMixin
from geometry_r15 import geometry_metrics
from navigation_r8 import VisibilityGraph

# Extend only the candidate bank, keeping the original first 22 indexes and
# the persistent candidate last. Pair-search index meanings remain unchanged.
source=textwrap.dedent(inspect.getsource(R10Mixin.library)).replace('def library(', 'def extended_library(').replace('    persistent=[]','    if self.r15_variant == "R15-C": specs.extend(self.geometry_specs(state))\n    persistent=[]').replace('uh=np.clip((target-h+180)%360-180,-45,45)/45','target=self.follow_routes(target,p,specs);uh=np.clip((target-h+180)%360-180,-45,45)/45')
namespace=dict(R10Mixin.library.__globals__);exec(compile(source,'r15_geometric_library','exec'),namespace);extended_library=namespace['extended_library']

class R15Mixin(AuditMixin):
    def initialize_r15(self,variant,buffer_m):
        self.r15_variant=variant;self.r15_buffer=float(buffer_m);self.r15_score_parameters=None;self.r15_capture_enabled=False;self.r15_capture=[]
        if variant=='R15-C':
            # Extra route clearance reserves turning room; it is not a new
            # feasibility tolerance. Every candidate still passes the hard test.
            self.r15_graph=VisibilityGraph(self.geo.sector,self.geo.obstacle,self.r15_buffer+1200.)
            self.r15_values={a:self.r15_graph.goal_value(goal) for a,goal in self.goals.items()}
    def metrics(self,paths,dt,commands,state,pars):
        m=HorizonMixin.metrics(self,paths,dt,commands,state,self.r15_score_parameters if self.r15_score_parameters is not None else pars)
        gm=geometry_metrics(paths,dt,self.geo.obstacle,self.r15_buffer);m.update(gm)
        # Recovery can be selected as minimum risk, but is never called safe.
        m['static_ok']=gm['geometric_safe'];m['both_ok'] &= gm['geometric_safe']
        return m
    def key(self,m,i):
        if m['both_ok'][i]:return (0,0.,0.,float(m['objective'][i]))
        # Parameter-independent minimum-risk lexicographic recovery. First
        # native exposure, then swept/buffer deficit; travel breaks exact ties.
        return (1,float(m['collision_s'][i]+m['restricted_s'][i]+m['outside_s'][i]+m['penetration_s'][i]+m['severity_s'][i]),float(m.get('geometric_contact_s',m['restricted_s'])[i]+m.get('geometric_deficit',m['restricted_s'])[i]/1000.+m['buffer_s'][i]),float(m['flight_s'][i]+m['terminal_s'][i]+m['terminal_turning_reserve'][i]+m['terminal_future_risk'][i]))
    def library(self,state,baseline,pars):
        out=extended_library(self,state,baseline,pars) if self.r15_variant=='R15-C' else R10Mixin.library(self,state,baseline,pars)
        self.r15_library=out;return out
    def evaluate_joint_arrays(self,p,d,u,state,pars):
        m,diag=R10Mixin.evaluate_joint_arrays(self,p,d,u,state,pars)
        if self.r15_capture_enabled:self.r15_capture.append((p.copy(),d.copy(),u.copy(),{k:v.copy() for k,v in m.items()}))
        return m,diag
    def geometry_specs(self,state):
        ids=state['ids'][:1] if self.single else state['ids'];now=state['time'];routes=[];tangents=[];waypoints=[]
        for i,a in enumerate(ids):
            p=state['p'][i];path,status=self.r15_values[a].route(p)
            if path is not None and len(path)>1:direction=path[1]-p
            else:
                # Explicit closest-boundary escape when the buffered graph
                # has no valid start; its safety is not assumed.
                boundary=nearest_points(shapely.Point(p),self.geo.obstacle.boundary)[1];direction=p-np.asarray(boundary.coords)[0]
                if np.linalg.norm(direction)<1e-6:direction=self.goals[a]-p
            heading=float(np.degrees(np.arctan2(direction[1],direction[0])));routes.append(heading);waypoints.append(path[1:].copy() if path is not None and len(path)>1 else None)
            boundary=nearest_points(shapely.Point(p),self.geo.obstacle.boundary)[1];normal=p-np.asarray(boundary.coords)[0];h=float(np.degrees(np.arctan2(normal[1],normal[0])));tangents.append((h-90,h+90))
        specs=[]
        for label,mode,target,offset in [('route_fast','route',165.584675,0),('route_cruise','route',152.403577,0),('route_slow','route',110.,0),('route_brake','route',90.,0),('route_left','route',110.,-20),('route_right','route',110.,20),('edge_left','left',110.,0),('edge_right','right',110.,0)]:
            per=[]
            for i,a in enumerate(ids):
                heading=routes[i]+offset if mode=='route' else tangents[i][0 if mode=='left' else 1]
                per.append(dict(family='hybrid' if target<140 else 'spatial',label=label,heading_kind='offset',heading_target=heading,heading_release=now+60,target=target,speed_release=now+60,after=152.403577,waypoints=waypoints[i] if mode=='route' else None,route_offset=offset))
            specs.append(per)
        return specs
    def follow_routes(self,target,positions,specs):
        for j,group in enumerate(specs):
            for i,spec in enumerate(group):
                route=spec.get('waypoints')
                if route is None or not len(route):continue
                route=np.asarray(route);pos=positions[j,i];visible=np.flatnonzero(self.r15_graph.visible(pos,route))
                if len(visible):
                    direction=route[visible[-1]]-pos
                    if np.linalg.norm(direction)>1e-6:target[j,i]=np.degrees(np.arctan2(direction[1],direction[0]))+spec.get('route_offset',0)
        return target
    def finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit):
        # The inherited candidates carry strict safe flags. Report explicit
        # recovery even when the legacy inside-recovery rule would allow it.
        from risk_controller import arrays
        p,d,u=arrays(chosen,list(chosen));gm=geometry_metrics(p[None],d[None],self.geo.obstacle,self.r15_buffer)
        detail['audit'].update(geometric_admissible=bool(gm['geometric_safe'][0]),geometric_contact_count=int(gm['geometric_contacts'][0]),geometric_minimum_clearance_m=float(gm['geometric_clearance'][0]),geometric_buffer_m=self.r15_buffer,minimum_risk_recovery=bool(detail['audit']['emergency'] or not gm['geometric_safe'][0]))
        detail['audit']['emergency']=bool(detail['audit']['emergency'] or not gm['geometric_safe'][0])
        return AuditMixin.finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit)
class R15SA(R15Mixin,R10SA):pass
class R15MA(R15Mixin,R10MA):pass
