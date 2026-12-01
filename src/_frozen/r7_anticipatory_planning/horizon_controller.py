"""Bounded receding-horizon ablations using the unchanged R6 physical costs."""
import r7_boot
import copy,time,inspect,textwrap
import numpy as np
from risk_controller import RiskMixin,RiskSA,RiskMA,PROFILES as R6PROFILES,field as r6_field,arrays,plans_from_arrays,bank as r6_bank,PRIMITIVES
from single_agent import SingleController
from continuous import ContinuousController,parameters,interactions,unit
from calibrated_predictor import advance
from geometry import D,signed,occupancy

PROFILES={f'H{h}':dict(horizon=h,multistage=False,guidance=False,boundary=False,terminal=False,passes=1,cpa=120) for h in [60,90,120,180]}
PROFILES['MultiStage']=dict(PROFILES['H120'],multistage=True)
PROFILES['Guidance']=dict(PROFILES['H60'],guidance=True)
PROFILES['Boundary']=dict(PROFILES['H60'],boundary=True)
PROFILES['Terminal']=dict(PROFILES['H120'],terminal=True)
PROFILES['Coord2']=dict(PROFILES['MultiStage'],passes=2)
PROFILES['H180_CPA']=dict(PROFILES['H180'],cpa=180)
PROFILES['Combined']=dict(PROFILES['MultiStage'],guidance=True,boundary=True,terminal=True,passes=2)

# Reuse exact R6 quadrature/occupancy/CPA implementation, changing only array/horizon lengths.
source=textwrap.dedent(inspect.getsource(RiskMixin.metrics)).replace('def metrics(', 'def horizon_metrics(').replace('np.arange(7)','np.arange(k+1)').replace("len(state['ids'])-1,6)","len(state['ids'])-1,k)").replace('dt[:,i].sum(1)<60-1e-7','dt[:,i].sum(1)<self.horizon-1e-7')
namespace=dict(RiskMixin.metrics.__globals__);exec(compile(source,'r7_horizon_metrics','exec'),namespace);base_metrics=namespace['horizon_metrics']
proposals={}
for single,klass in [(True,SingleController),(False,ContinuousController)]:
    src=textwrap.dedent(inspect.getsource(klass.proposal)).replace('range(6)','range(self.horizon//10)');ns=dict(klass.proposal.__globals__);exec(compile(src,'r7_field_prediction','exec'),ns);proposals[single]=ns['proposal']

def extended_interactions(state):
    dp,dv,tc,cpa,dist,links=interactions(state);tc=np.clip(-np.sum(dp*dv,axis=-1)/np.maximum(np.sum(dv*dv,axis=-1),1e-9),0,state.get('_cpa_horizon',120));cpa=np.linalg.norm(dp+tc[...,None]*dv,axis=-1)
    return dp,dv,tc,cpa,dist,links
field_ns=dict(r6_field.__globals__);field_ns['interactions']=extended_interactions;exec(compile(textwrap.dedent(inspect.getsource(r6_field)),'r7_cpa_field','exec'),field_ns);cpa_field=field_ns['field']

def bank(controller,state,n,multistage=False):
    hzn=controller.horizon;goals=np.array([controller.goals[a] for a in state['ids'][:n]])
    modes=[(float(h*45),float(v),0) for h,v in PRIMITIVES]
    if multistage:modes += [(h,v,delay) for delay in [30,60] for h in [-60,-30,0,30,60] for v in [-1,0,1]]
    count=len(modes);p=np.broadcast_to(state['p'][:n],(count,n,2)).copy();h=np.broadcast_to(state['h'][:n],(count,n)).copy();v=np.broadcast_to(state['v'][:n],(count,n)).copy();alive=np.ones_like(h,bool)
    offsets=np.array([x[0] for x in modes]);speed=np.array([x[1] for x in modes]);delay=np.array([x[2] for x in modes]);target=h+offsets[:,None];paths=[p.copy()];commands=[];durations=[]
    for k in range(hzn//10):
        if k and k%3==0 and multistage:
            returning=(delay>0)&(k*10>=delay)
            if returning.any():
                points=p[returning];grad=np.zeros_like(points);eps=150.
                for i,a in enumerate(state['ids'][:n]):
                    x=points[:,i];grad[:,i,0]=(controller.values[a](x+[eps,0])-controller.values[a](x-[eps,0]))/(2*eps);grad[:,i,1]=(controller.values[a](x+[0,eps])-controller.values[a](x-[0,eps]))/(2*eps)
                direction=unit(-grad);zero=np.linalg.norm(grad,axis=-1)<1e-12;direction[zero]=unit(np.broadcast_to(goals,points.shape)-points)[zero]
                target[returning]=np.degrees(np.arctan2(direction[...,1],direction[...,0]))
        vel=np.broadcast_to(speed[:,None],h.shape).copy();vel[(delay>0)&(k*10>=delay)]=0
        u=np.stack([np.clip((target-h+180)%360-180,-45,45)/45,vel],-1);u[~alive]=0
        q,hh,vv,dt=advance(p,h,v,u,state['increment'][:n],state['vmin'][:n],state['vmax'][:n],goals);dt[~alive]=0;q[~alive]=p[~alive]
        commands.append(u);durations.append(dt);paths.append(q.copy());alive &= np.linalg.norm(q-goals,axis=-1)>5000+1e-7;p,h,v=q,hh,vv
    return np.stack(paths,2),np.stack(durations,2),np.stack(commands,2)

class HorizonMixin:
    def field_command(self,state,pars):return self.field(state,pars)[0][0] if not self.single else self.field(state,pars)[0]
    def field_commands(self,state,pars):return self.field(state,pars)[0]
    def field(self,state,pars):return cpa_field(self,dict(state,_cpa_horizon=self.options['cpa']),pars,self.single)
    def proposal(self,state,pars):return proposals[self.single](self,state,pars)
    def extend(self,plans,state):
        if self.horizon==60:return plans
        result=copy.deepcopy(plans)
        for i,a in enumerate(state['ids'][:1] if self.single else state['ids']):
            plan=result[a];p=state['p'][i].copy();h=float(state['h'][i]);v=float(state['v'][i]);alive=True
            for u in plan['commands']:
                q,hh,vv,dt=advance(p,h,v,u,state['increment'][i],state['vmin'][i],state['vmax'][i],self.goals[a]);p,h,v=q,hh,vv
            p=plan['path'][-1].copy();alive=bool(np.linalg.norm(p-self.goals[a])>5000+1e-7 and np.sum(plan['durations'])>=60-1e-7);target=h;speed=plan['commands'][-1,1];pp=list(plan['path']);dd=list(plan['durations']);uu=list(plan['commands'])
            while len(dd)<self.horizon//10:
                u=np.array([np.clip((target-h+180)%360-180,-45,45)/45,speed]) if alive else np.zeros(2)
                q,hh,vv,dt=advance(p,h,v,u,state['increment'][i],state['vmin'][i],state['vmax'][i],self.goals[a])
                if not alive:q=p.copy();dt=0.
                pp.append(q.copy());dd.append(float(dt));uu.append(u);alive &= np.linalg.norm(q-self.goals[a])>5000+1e-7;p,h,v=q,hh,vv
            result[a]=dict(path=np.array(pp),durations=np.array(dd),commands=np.array(uu),captured=not alive)
        return result
    def metrics(self,paths,dt,commands,state,pars):
        m=base_metrics(self,paths,dt,commands,state,pars);q,n,k=dt.shape;terminal=paths[:,:,-1];live=dt.sum(2)>=self.horizon-1e-7;future=np.zeros(q);reserve=np.zeros(q);reentry=np.zeros(q,bool)
        if self.options['boundary'] or self.options['terminal']:
            velocity=(paths[:,:,-1]-paths[:,:,-2])/np.maximum(dt[:,:,-1,None],1e-12);speed=np.linalg.norm(velocity,axis=-1);direction=unit(velocity);turn=speed**2/(9.80665*np.tan(np.radians(25)))+20*speed
            eps=150.
            for poly,inside_positive,enabled in [(self.geo.sector,True,True),(self.geo.obstacle,False,self.options['terminal'])]:
                if not enabled:continue
                distance=signed(terminal,poly,inside_positive);grad=np.stack([(signed(terminal+[eps,0],poly,inside_positive)-signed(terminal-[eps,0],poly,inside_positive))/(2*eps),(signed(terminal+[0,eps],poly,inside_positive)-signed(terminal-[0,eps],poly,inside_positive))/(2*eps)],-1)
                approaching=np.maximum(0,-np.sum(direction*unit(grad),axis=-1));risk=(np.maximum(0,1-distance/np.maximum(turn,1))**2*approaching*live).sum(1);reserve+=30*risk
            if self.options['terminal']:
                points=terminal;vel=velocity
                if self.single:
                    intr=state['p'][1:]+self.horizon*state['velocity'][1:];points=np.concatenate([points,np.broadcast_to(intr,(q,*intr.shape))],1);vel=np.concatenate([vel,np.broadcast_to(state['velocity'][1:],(q,*state['velocity'][1:].shape))],1);ii=np.zeros(len(intr),int);jj=np.arange(1,len(intr)+1)
                else:ii,jj=np.triu_indices(n,1)
                dp=points[:,ii]-points[:,jj];dv=vel[:,ii]-vel[:,jj];tc=np.clip(-np.sum(dp*dv,axis=-1)/np.maximum(np.sum(dv*dv,axis=-1),1e-12),0,30);cpa=np.linalg.norm(dp+tc[...,None]*dv,axis=-1)
                active=live[:,ii] if self.single else live[:,ii]&live[:,jj];future=30*(np.maximum(0,1-cpa/11000)**2*active).sum(1)
            initial=np.maximum(0,-signed(state['p'][:n],self.geo.sector,True));end=np.maximum(0,-signed(terminal,self.geo.sector,True));sample=paths[:,:,:-1,None]+np.linspace(0,1,5)[None,None,None,:,None]*np.diff(paths,axis=2)[:,:,:,None]
            deepest=np.maximum(0,-signed(sample,self.geo.sector,True)).max((2,3));outside_per=((1-occupancy(paths[:,:,:-1],paths[:,:,1:],self.geo.sector))*dt).sum(2)
            recovering=(initial[None]>0)&(end<initial[None]-1e-6)&(deepest<=initial[None]+1e-6);sector_ok=np.all((outside_per<=1e-7)|recovering,axis=1);reentry=recovering.any(1)
            m['both_ok']=m['static_ok']&m['separation_ok']&sector_ok
        m['terminal_turning_reserve']=reserve;m['terminal_future_risk']=future;m['objective']+=reserve+future;m['reentry']=reentry
        return m
    def key(self,m,i):
        tail=m['terminal_turning_reserve'][i]+m['terminal_future_risk'][i]
        return (int(not m['both_ok'][i]),float(m['exposure'][i]+tail) if not m['both_ok'][i] else 0.,float(m['buffer_s'][i]) if not m['both_ok'][i] else 0.,float(m['objective'][i]))
    def execute(self,state,action,commit=True):
        started=time.perf_counter();self.horizon=self.options['horizon'];ids=state['ids'][:1] if self.single else state['ids'];n=len(ids)
        if self.r7_profile=='H60':
            chosen,detail=RiskMixin.execute(self,state,action,commit=commit);self.record(chosen,state,detail);return chosen,detail
        raw=np.asarray(action);pars=np.r_[np.exp(np.log(4)*np.clip(raw[:2],-1,1)),np.clip(raw[2],-1,1)] if self.single else parameters(raw,state)
        proposal=self.proposal(state,pars);pa,pd,pu=arrays(proposal,ids);pm=self.metrics(pa[None],pd[None],pu[None],state,pars)
        candidates=[proposal];legacy=False
        if pm['restricted_s'][0]>1e-7 or pm['outside_s'][0]>1e-7 or pm['collision_s'][0]>1e-7:
            legacy=True
            if self.single:
                c,_=self.beam.candidates(state,0);candidates += [self.extend({ids[0]:x},state) for x in c]
            else:
                self.fallback.priority_policy(copy.deepcopy(state));candidates.append(self.extend(self.fallback.selected_plans,state))
        pp,dd,uu=zip(*(arrays(x,ids) for x in candidates));bp,bd,bu=bank(self,state,n,self.options['multistage']);paths=np.concatenate([np.array(pp),bp]);duration=np.concatenate([np.array(dd),bd]);commands=np.concatenate([np.array(uu),bu])
        m=self.metrics(paths,duration,commands,state,pars);best=min(range(len(paths)),key=lambda i:self.key(m,i));chosen_arrays=(paths[best].copy(),duration[best].copy(),commands[best].copy());bestkey=self.key(m,best);generated=[m];passes=0;skipped=False
        if not m['both_ok'].any() and n>1:
            for stage in range(self.options['passes']):
                passes+=1
                for i in range(n):
                    if time.perf_counter()-started>2.:skipped=True;break
                    size=len(bp);px=np.repeat(chosen_arrays[0][None],size,0);dx=np.repeat(chosen_arrays[1][None],size,0);ux=np.repeat(chosen_arrays[2][None],size,0);px[:,i]=bp[:,i];dx[:,i]=bd[:,i];ux[:,i]=bu[:,i]
                    mm=self.metrics(px,dx,ux,state,pars);j=min(range(size),key=lambda j:self.key(mm,j));generated.append(mm)
                    if self.key(mm,j)<bestkey:chosen_arrays=(px[j].copy(),dx[j].copy(),ux[j].copy());bestkey=self.key(mm,j)
                if skipped or bestkey[0]==0:break
        selected=self.metrics(*(x[None] for x in chosen_arrays),state,pars);joined={k:np.concatenate([g[k] for g in generated]) for k in generated[0]}
        assert not(joined['both_ok'].any() and not selected['both_ok'][0]);chosen=plans_from_arrays(*chosen_arrays,ids)
        for a in ids:chosen[a]['captured']=bool(chosen[a]['durations'].sum()<self.horizon-1e-7)
        pre=np.array([proposal[a]['commands'][0] for a in ids]);post=np.array([chosen[a]['commands'][0] for a in ids]);changed=np.any(abs(pre-post)>1e-7,axis=1);_,parts=self.field(state,pars)
        audit=dict(generated_candidates=len(joined['objective']),restricted_safe_candidates=int(joined['static_ok'].sum()),separation_safe_candidates=int(joined['separation_ok'].sum()),both_safe_candidates=int(joined['both_ok'].sum()),minimum_candidate_separation_m=float(joined['min_separation'].min()),maximum_candidate_separation_m=float(joined['min_separation'].max()),selected_predicted_separation_m=float(selected['min_separation'][0]),selected_predicted_restricted_s=float(selected['restricted_s'][0]),selected_predicted_collision_s=float(selected['collision_s'][0]),selected_predicted_outside_s=float(selected['outside_s'][0]),emergency=bool(not selected['both_ok'][0]),safer_candidate_rejected=False,inside_recovery=bool(selected['recovery'][0]),sector_reentry=bool(selected['reentry'][0]),horizon_s=self.horizon,cpa_horizon_s=self.options['cpa'],coordinate_passes=passes,runtime_expansion_skipped=skipped,cost_components={k:float(selected[k][0]) for k in ['terminal_s','flight_s','static_adaptive','dynamic_adaptive','boundary','static_mandatory','dynamic_mandatory','terminal_turning_reserve','terminal_future_risk','objective']})
        if commit:self.previous=dict(zip(ids,pars[None] if self.single else pars.copy()));self.last=dict(zip(ids,post.copy()));self.fallback.previous_commands=copy.deepcopy(self.last)
        detail=dict(parameters=pars[None] if self.single else pars,proposed_commands=pre,executed_commands=post,override=bool(changed.any()),override_aircraft_fraction=float(changed.mean()),fallback_called=legacy,decision_s=time.perf_counter()-started,audit=audit,field_components={k:v.tolist() for k,v in parts.items()},predicted_first_positions={a:chosen[a]['path'][1].copy() for a in ids})
        self.record(chosen,state,detail);return chosen,detail
    def record(self,chosen,state,detail):
        if not hasattr(self,'r7_predictions'):self.r7_predictions=[]
        if self.record_predictions and int(state['time'])%30==0:
            self.r7_predictions.append(dict(time=state['time'],horizon=self.horizon,plans=copy.deepcopy(chosen),observable_intruders=None if not self.single else dict(ids=state['ids'][1:],position=state['p'][1:].copy(),velocity=state['velocity'][1:].copy()),audit=copy.deepcopy(detail['audit'])))

class HorizonSA(HorizonMixin,RiskSA):pass
class HorizonMA(HorizonMixin,RiskMA):pass
