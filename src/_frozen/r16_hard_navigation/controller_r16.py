"""R16 ablations: hard terminal, consistent guidance, anticipatory continuation."""
import r16_boot
import inspect,textwrap,types,time
import numpy as np
import shapely
from shapely.ops import nearest_points
from controller_r15 import R15Mixin,R15SA,R15MA
from controller_r10 import R10Mixin
from horizon_controller import HorizonMixin,bank,cpa_field
from risk_controller import arrays,field as r6_field
from speed_model import step,target_action
from geometry_r15 import geometry_metrics
from navigation_r16 import HardNavigation,VREF

# Clone only local experiment functions; no previous controller files change.
src=textwrap.dedent(inspect.getsource(r6_field));start=src.index('    grad=np.empty');end=src.index('    dp,dv,tc',start)
src=src[:start]+"    attract=controller.route_direction(p,ids);gd=attract.copy()\n"+src[end:]
ns=dict(cpa_field.__globals__);exec(compile(src,'r16_field','exec'),ns);hard_field=ns['field']
src=textwrap.dedent(inspect.getsource(bank));start=src.index('                points=p[returning]');end=src.index('                target[returning]',start)
src=src[:start]+"                points=p[returning];direction=controller.route_direction(points,state['ids'][:n])\n"+src[end:]
ns=dict(bank.__globals__);exec(compile(src,'r16_bank','exec'),ns);hard_bank=ns['bank']
hard_horizon=types.FunctionType(HorizonMixin.execute.__code__,dict(HorizonMixin.execute.__globals__,bank=hard_bank),argdefs=HorizonMixin.execute.__defaults__)
src=textwrap.dedent(inspect.getsource(R10Mixin.execute)).replace("if self.commitments and m['both_ok'][persistent]", "if self.commitments and (self.r16_variant!='R16-C' or m['continuation_viable'][persistent] or not m['continuation_viable'][bestindex]) and m['both_ok'][persistent]")
ns=dict(R10Mixin.execute.__globals__,HorizonMixin=types.SimpleNamespace(execute=hard_horizon));exec(compile(src,'r16_execute','exec'),ns);hard_execute=ns['execute']

class R16Mixin(R15Mixin):
    def initialize_r16(self,variant,e):
        self.initialize_r15('R15-C',500.);self.r16_variant=variant;self.nav=HardNavigation(self.geo,self.goals,{s.ac_id:e.project(s.start) for s in e.scene.agents},e.scene.center,{s.ac_id:s.goal for s in e.scene.agents});self.navigation_rows=[];self.route_previous={};self.viability_cache={}
        if variant!='R16-A':self.r15_graph=self.nav.graph;self.r15_values=self.nav.values
    def route_direction(self,p,ids):
        p=np.asarray(p);out=np.empty_like(p)
        for i,a in enumerate(ids):out[...,i,:]=self.nav.direction(a,p[...,i,:])
        return out
    def nominal(self,p,ids):
        if self.r16_variant=='R16-A':return R10Mixin.nominal(self,p,ids)
        d=self.route_direction(p,ids);return np.degrees(np.arctan2(d[...,1],d[...,0]))
    def field(self,state,pars):
        if self.r16_variant=='R16-A':return HorizonMixin.field(self,state,pars)
        return hard_field(self,dict(state,_cpa_horizon=self.options['cpa']),pars,self.single)
    def metrics(self,paths,dt,commands,state,pars):
        m=R15Mixin.metrics(self,paths,dt,commands,state,pars);q,n,k=dt.shape;live=dt.sum(2)>=self.horizon-1e-7;dist=np.zeros((q,n));ids=state['ids'][:n]
        for i,a in enumerate(ids):dist[:,i]=self.nav.query(a,paths[:,i,-1])[0]
        dist[~live]=0.;hard=dist.sum(1)/VREF;m['objective']+=hard-m['terminal_s'];m['terminal_s']=hard;m['navigation_reachable']=np.isfinite(hard)
        # Invalid terminal states cannot be classified as route-admissible.
        m['both_ok'] &= m['navigation_reachable'];m['continuation_viable']=np.ones(q,bool);m['no_continuation_count']=np.zeros(q)
        if self.r16_variant=='R16-C':
            viable=self.continuation(paths,dt,state,live);m['continuation_viable']=viable.all(1);m['no_continuation_count']=(~viable).sum(1)
        return m
    def continuation(self,paths,dt,state,live):
        q,n=live.shape;out=np.ones((q,n),bool)
        for i,a in enumerate(state['ids'][:n]):
            vel=(paths[:,i,-1]-paths[:,i,-2])/np.maximum(dt[:,i,-1,None],1e-9);h=np.degrees(np.arctan2(vel[:,1],vel[:,0]));v=np.linalg.norm(vel,axis=1);keys=[(a,*p,float(hh),float(vv)) for p,hh,vv in zip(paths[:,i,-1],h,v)];todo=list(dict.fromkeys(key for j,key in enumerate(keys) if live[j,i] and key not in self.viability_cache))
            if todo:
                base=np.array([key[1:3] for key in todo]);p=np.repeat(base,2,axis=0);hh=np.repeat([key[3] for key in todo],2);vv=np.repeat([key[4] for key in todo],2);target=np.tile([152.403577,90.],len(todo));pp=[p.copy()];dd=[]
                for _ in range(3):
                    direction=self.nav.direction(a,p);heading=np.degrees(np.arctan2(direction[:,1],direction[:,0]));u=np.stack([np.clip((heading-hh+180)%360-180,-45,45)/45,target_action(vv,target)],-1);p,hh,vv,d=step(p,hh,vv,u,self.goals[a]);pp.append(p.copy());dd.append(d)
                path=np.stack(pp,1)[:,None];dur=np.stack(dd,1)[:,None];gm=geometry_metrics(path,dur,self.geo.obstacle,500.);sector=np.all(shapely.covers(self.geo.sector,shapely.linestrings(np.stack([path[:,:,:-1],path[:,:,1:]],-2).reshape(-1,2,2))).reshape(len(p),-1),axis=1);reachable=np.isfinite(self.nav.query(a,p)[0]);good=(gm['geometric_safe']&sector&reachable).reshape(-1,2).any(1)
                self.viability_cache.update(zip(todo,good))
            out[:,i]=[not live[j,i] or self.viability_cache[key] for j,key in enumerate(keys)]
        return out
    def key(self,m,i):
        if self.r16_variant=='R16-C' and m['both_ok'][i]:return (0,int(not m['continuation_viable'][i]),float(m['no_continuation_count'][i]),float(m['objective'][i]))
        return R15Mixin.key(self,m,i)
    def geometry_specs(self,state):
        specs=R15Mixin.geometry_specs(self,state)
        if self.r16_variant=='R16-A':return specs
        for group in specs:
            for i,s in enumerate(group):
                s['adaptive_lookahead']=True;s['turn_radius_m']=float(state['v'][i]**2/(9.80665*np.tan(np.radians(25))));s['lookahead_m']=float(np.clip(20*state['v'][i]+s['turn_radius_m'],2500,10000))
                if self.r16_variant=='R16-C' and s.get('waypoints') is not None and len(s['waypoints'])>1:
                    route=np.asarray(s['waypoints']);p=state['p'][i];d=route[0]-p;after=route[1]-route[0];angle=np.arccos(np.clip(np.dot(d,after)/max(np.linalg.norm(d)*np.linalg.norm(after),1e-9),-1,1));lead=s['turn_radius_m']*np.tan(min(angle/2,1.2))+20*state['v'][i]
                    # Offset locally away from the nearest obstacle before a corner;
                    # candidate propagation, not waypoint geometry, decides safety.
                    if angle>.15 and np.linalg.norm(d)<lead+6000:
                        edge=nearest_points(shapely.Point(route[0]),self.geo.obstacle)[1];normal=route[0]-np.asarray(edge.coords)[0];normal/=max(np.linalg.norm(normal),1e-9);offset=min(6000.,max(500.,s['turn_radius_m']*(1-np.cos(angle))))
                        corner=route[0]+normal*offset
                        if self.nav.graph.valid(corner) and self.nav.graph.visible(p,corner):s['waypoints']=np.vstack([corner,route[1:]])
                        available=max(600.,np.linalg.norm(d)-20*state['v'][i]);safe_v=np.sqrt(9.80665*np.tan(np.radians(25))*available/max(np.tan(min(angle/2,1.2)),.2));s['target']=min(s['target'],float(np.clip(safe_v,90.,165.584675)));s['anticipated_turn']=True
        return specs
    def follow_routes(self,target,positions,specs):
        if self.r16_variant=='R16-A':return R15Mixin.follow_routes(self,target,positions,specs)
        for j,group in enumerate(specs):
            for i,spec in enumerate(group):
                route=spec.get('waypoints')
                if route is None or not len(route):continue
                pos=positions[j,i];route=np.asarray(route);visible=np.flatnonzero(self.nav.graph.visible(pos,route))
                if not len(visible):continue
                look=spec.get('lookahead_m',5000.);previous=pos;aim=route[visible[0]]
                # Walk the route by adaptive arc length, accepting a shortcut
                # only when the connector itself is hard-visible.
                for point in route:
                    length=np.linalg.norm(point-previous);trial=previous+(point-previous)*min(1.,look/max(length,1e-9))
                    if self.nav.graph.visible(pos,trial):aim=trial
                    else:break
                    look-=length
                    if look<=0:break
                    previous=point
                direction=aim-pos
                target[j,i]=np.degrees(np.arctan2(direction[1],direction[0]))+spec.get('route_offset',0)
        return target
    def execute(self,state,action,commit=True):
        self.nav.reset();self.viability_cache={}
        return R10Mixin.execute(self,state,action,commit) if self.r16_variant=='R16-A' else hard_execute(self,state,action,commit)
    def finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit):
        ids=list(chosen);p,d,u=arrays(chosen,ids);m=self.metrics(p[None],d[None],u[None],state,np.asarray(detail['parameters'])[0] if self.single else np.asarray(detail['parameters']))
        detail['audit'].update(navigation_terminal_reachable=bool(m['navigation_reachable'][0]),continuation_viable=bool(m['continuation_viable'][0]),no_continuation_count=int(m['no_continuation_count'][0]),navigation_query_seconds=self.nav.query_seconds,navigation_cache_hits=self.nav.hits,navigation_cache_misses=self.nav.misses)
        for i,a in enumerate(ids):
            distance,index=self.nav.query(a,state['p'][i]);old=self.route_previous.get(a);self.route_previous[a]=int(index);spec=specs[i] if specs else {};self.navigation_rows.append(dict(time=state['time'],agent=a,feasible_remaining_m=float(distance),euclidean_remaining_m=float(np.linalg.norm(self.goals[a]-state['p'][i])),route_node=int(index),route_switch=old is not None and old!=int(index),predicted_terminal_s=float(m['terminal_s'][0]),continuation_viable=bool(m['continuation_viable'][0]),no_continuation_count=int(m['no_continuation_count'][0]),anticipated_turn=spec.get('anticipated_turn',False),turn_radius_m=float(state['v'][i]**2/(9.80665*np.tan(np.radians(25)))),lookahead_m=spec.get('lookahead_m'),no_safe_candidates=detail['audit']['both_safe_candidates']==0))
        return R15Mixin.finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit)
class R16SA(R16Mixin,R15SA):pass
class R16MA(R16Mixin,R15MA):pass
