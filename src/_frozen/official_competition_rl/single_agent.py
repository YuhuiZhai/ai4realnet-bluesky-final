"""Priority-free R4. Scripted traffic is forecast, never controlled or rerouted."""
import bootstrap
import copy,time
import numpy as np
from continuous import ContinuousController,FEATURES,MAX_AIRCRAFT,unit,interactions
from geometry import D,signed
from calibrated_predictor import advance
from joint import evaluate_joint,pair_segment,selection_key
from planner import Planner
from common import BASE

def own_state(state):
    return {k:([v[0]] if k=='ids' else v[:1].copy() if isinstance(v,np.ndarray) and v.ndim else copy.deepcopy(v)) for k,v in state.items()}

class SingleController(ContinuousController):
    def __init__(self,geo,goals):
        super().__init__(geo,goals)
        self.beam=Planner(geo,goals,{**BASE,'traffic':'cv'})
    def observation(self,state,update=True):
        obs=super().observation(own_state(state),update).reshape(MAX_AIRCRAFT,FEATURES)
        dp,dv,tc,cpa,distance,linked=interactions(state)
        if len(state['ids'])>1:
            j=1+np.argmin(distance[0,1:]);h=np.radians(state['h'][0]);forward=np.array([np.cos(h),np.sin(h)]);right=np.array([-np.sin(h),np.cos(h)])
            obs[0,26:32]=[dp[0,j]@forward/30000,dp[0,j]@right/30000,dv[0,j]@forward/300,dv[0,j]@right/300,cpa[0,j]/D,tc[0,j]/120]
            obs[0,32]=linked[0].sum()/10;obs[0,33]=len(state['ids'])/MAX_AIRCRAFT
        return np.clip(obs,-10,10).ravel().astype(np.float32)
    def field_command(self,state,pars):
        p=state['p'][0];a=state['ids'][0];goal=self.goals[a];goal_dir=unit(goal-p);eps=150.
        v=self.values[a](p+np.array([[eps,0],[-eps,0],[0,eps],[0,-eps]]))*150
        grad=np.array([v[0]-v[1],v[2]-v[3]])/(2*eps);attraction=unit(-grad) if np.linalg.norm(grad)>1e-6 else goal_dir
        dp=state['p'][1:]-p;dv=state['velocity'][1:]-state['velocity'][0]
        tc=np.clip(-np.sum(dp*dv,axis=1)/np.maximum(np.sum(dv*dv,axis=1),1e-9),0,120)
        cpa=np.linalg.norm(dp+tc[:,None]*dv,axis=1);distance=np.linalg.norm(dp,axis=1)
        closest=-(dp+np.minimum(tc,60)[:,None]*dv);away=unit(closest)
        coincidence=np.linalg.norm(closest,axis=1)<100;away[coincidence]=unit(-dp)[coincidence]
        strength=np.maximum(0,1-cpa/(2.5*D))*np.exp(-tc/90)*np.maximum(0,1-distance/60000)
        # Ownship carries all avoidance burden; no relative-priority variable.
        traffic=(2*strength[:,None]*away).sum(0)
        probe=p+goal_dir*7000
        def energy(x):return np.maximum(0,1-signed(x,self.geo.obstacle)/12000)**2+np.maximum(0,1-signed(x,self.geo.sector,True)/12000)**2
        ev=energy(probe+np.array([[eps,0],[-eps,0],[0,eps],[0,-eps]]))
        repulse=-np.array([ev[0]-ev[1],ev[2]-ev[3]])/(2*eps)*6000
        direction=unit(attraction+pars[0]*repulse+1.4*pars[1]*traffic+.8*pars[2]*np.array([-goal_dir[1],goal_dir[0]]))
        turn=(np.degrees(np.arctan2(direction[1],direction[0]))-state['h'][0]+180)%360-180
        burden=np.clip(2*strength.sum(),0,1)
        desired=np.clip(155-30*burden*pars[1]/(1+pars[1]),state['vmin'][0],state['vmax'][0])
        return np.array([np.tanh(turn/45),np.tanh((desired-state['v'][0])/max(state['increment'][0],1))])
    def proposal(self,state,pars):
        pred=copy.deepcopy(state);a=state['ids'][0];plan=dict(path=[state['p'][0].copy()],commands=[],durations=[],captured=False)
        alive=True
        for k in range(6):
            u=self.field_command(pred,pars) if alive else np.zeros(2)
            p,h,v,dt=advance(pred['p'][:1],pred['h'][:1],pred['v'][:1],u[None],pred['increment'][:1],pred['vmin'][:1],pred['vmax'][:1],np.array([self.goals[a]]))
            if not alive:p=pred['p'][:1].copy();dt[:]=0
            plan['path'].append(p[0].copy());plan['commands'].append(u);plan['durations'].append(dt[0])
            alive=alive and np.linalg.norm(p[0]-self.goals[a])>5000+1e-7
            pred['p'][0]=p[0];pred['h'][0]=h[0];pred['v'][0]=v[0]
            pred['velocity'][0]=v[0]*np.array([np.cos(np.radians(h[0])),np.sin(np.radians(h[0]))])
            pred['p'][1:]=state['p'][1:]+(k+1)*10*state['velocity'][1:]
        plan['captured']=not alive
        for k in ['path','commands','durations']:plan[k]=np.asarray(plan[k])
        return {a:plan}
    def evaluate(self,plans,state):
        m=evaluate_joint(plans,self.geo,self.values,60,self.last);a=state['ids'][0];plan=plans[a];minimum=np.inf;violating=0;seconds=deficit=0.
        for j in range(1,len(state['ids'])):
            duration=0
            for k,dt in enumerate(plan['durations']):
                q=state['p'][j]+10*k*state['velocity'][j]
                z=pair_segment(plan['path'][k],plan['path'][k+1],q,q+dt*state['velocity'][j],dt)
                minimum=min(minimum,z['min_separation']);duration+=z['collision_duration_s'];deficit+=z['collision_deficit_integral_s']
            violating+=int(duration>1e-7);seconds+=duration
        m.update(min_separation=minimum if np.isfinite(minimum) else None,collision_duration_s=seconds,collision_deficit_integral_s=deficit,violating_pairs=violating)
        m['violating_entities']=m['violating_aircraft']+violating;m['any_violation']=bool(m['violating_entities'])
        m['unsafe_exposure_s']=deficit+m['restricted_s']+m['outside_s'];m['unsafe_duration_s']=seconds+m['restricted_s']+m['outside_s']
        return m
    def execute(self,state,action,commit=True):
        start=time.perf_counter();raw=np.asarray(action).reshape(3);pars=np.r_[np.exp(np.log(4)*np.clip(raw[:2],-1,1)),np.clip(raw[2],-1,1)]
        proposed=self.proposal(state,pars);pm=self.evaluate(proposed,state);chosen=proposed;em=pm;a=state['ids'][0]
        if pm['any_violation']:
            candidates,_=self.beam.candidates(state,0)
            alternative={a:candidates[0]};fm=self.evaluate(alternative,state)
            if selection_key(fm)<selection_key(pm):chosen=alternative;em=fm
        pre=proposed[a]['commands'][:1];post=chosen[a]['commands'][:1];changed=np.any(np.abs(post-pre)>1e-7)
        if commit:self.previous={a:pars.copy()};self.last={a:post[0].copy()}
        return chosen,dict(parameters=pars[None],proposed_commands=pre,executed_commands=post,proposed_metrics=pm,executed_metrics=em,override=bool(changed),override_aircraft_fraction=float(changed),fallback_called=bool(pm['any_violation']),decision_s=time.perf_counter()-start)
