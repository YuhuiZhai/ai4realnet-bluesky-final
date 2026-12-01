"""Independent field weights, mandatory penalties and bounded safety-first search."""
import r6_boot
import copy,time
import numpy as np
import shapely
from geometry import Geometry,D,signed,occupancy
from continuous import ContinuousController,unit,interactions,parameters
from single_agent import SingleController
from calibrated_predictor import advance
from joint import evaluate_joint,selection_key

PROFILES={name:dict(static=s,dynamic=d,penalty=False,safety=False,buffer=D) for name,s,d in [('Baseline',1,1),('S5',5,1),('D5',1,5),('SD5',5,5),('SD10',10,10),('SD20',20,20)]}
PROFILES['Penalty']=dict(static=5,dynamic=5,penalty=True,safety=False,buffer=10000.)
for b in [9260,10000,11000]:PROFILES[f'SF{b}']=dict(static=5,dynamic=5,penalty=True,safety=True,buffer=float(b))
M_STATIC=50.;PENETRATION=50.;M_DYNAMIC=50.;SEVERITY=50.;BUFFER_WEIGHT=10.
PRIMITIVES=np.array([(h/45.,v) for h in [0,-20,20,-45,45] for v in [0,-1,1]],float)

class RiskGeometry(Geometry):
    """Same exact polygons and finite graph; stronger static navigation cost."""
    def risk(self,points):
        r=super().risk(points);d=signed(points,self.obstacle)
        r[...,0]+=M_STATIC*(d<0)+PENETRATION*np.maximum(0,-d/3000)**2
        return r

def field(controller,state,pars,single):
    conf=controller.conf;n=1 if single else len(state['ids']);p=state['p'][:n];ids=state['ids'][:n]
    goals=np.array([controller.goals[a] for a in ids]);gd=unit(goals-p);eps=150.
    grad=np.empty((n,2))
    for i,a in enumerate(ids):
        vals=controller.values[a](p[i]+np.array([[eps,0],[-eps,0],[0,eps],[0,-eps]]))*150
        grad[i]=np.array([vals[0]-vals[1],vals[2]-vals[3]])/(2*eps)
    attract=unit(-grad);zero=np.linalg.norm(grad,axis=1)<1e-6;attract[zero]=gd[zero]
    dp,dv,tc,cpa,dist,links=interactions(state)
    away=unit(-(dp+np.minimum(tc,60)[...,None]*dv));coincident=np.linalg.norm(dp+np.minimum(tc,60)[...,None]*dv,axis=-1)<100
    away[coincident]=unit(-dp)[coincident]
    strength=np.maximum(0,1-cpa/(2.5*D))*np.exp(-tc/90)*np.maximum(0,1-dist/60000);np.fill_diagonal(strength,0)
    if 'active_model' in state:strength[~state['active_model'],:]=0;strength[:,~state['active_model']]=0
    if single:
        astatic=np.array([pars[0]]);adynamic=np.array([pars[1]]);beta=np.array([pars[2]]);relative=np.full_like(strength,2.)
    else:
        astatic=adynamic=pars[:,0];beta=pars[:,2];relative=2*pars[None,:,1]/np.maximum(pars[:,None,1]+pars[None,:,1],1e-9)
    traffic=np.sum(strength[:n,:,None]*relative[:n,:,None]*away[:n],axis=1)
    probe=p+gd*7000
    def energy(x):
        ds=signed(x,controller.geo.obstacle);db=signed(x,controller.geo.sector,True)
        return np.stack([np.maximum(0,1-ds/12000)**2,np.maximum(0,1-db/12000)**2,
            M_STATIC*(ds<0)+PENETRATION*np.maximum(0,-ds/12000)**2],-1)
    gradients=np.empty((n,3,2))
    for k in range(2):
        delta=np.zeros(2);delta[k]=eps;gradients[:,:,k]=-(energy(probe+delta)-energy(probe-delta))/(2*eps)*6000
    static=conf['static']*astatic[:,None]*gradients[:,0];boundary=astatic[:,None]*gradients[:,1]
    dynamic=1.4*conf['dynamic']*adynamic[:,None]*traffic
    mandatory_static=gradients[:,2] if conf['penalty'] else np.zeros_like(p)
    severity=BUFFER_WEIGHT*np.maximum(0,1-cpa/conf['buffer'])**2+M_DYNAMIC*(cpa<D)+SEVERITY*np.maximum(0,1-cpa/D)**2
    np.fill_diagonal(severity,0)
    if 'active_model' in state:severity[~state['active_model'],:]=0;severity[:,~state['active_model']]=0
    mandatory_dynamic=np.sum(severity[:n,:,None]*away[:n],axis=1) if conf['penalty'] else np.zeros_like(p)
    directional=.8*beta[:,None]*np.c_[-gd[:,1],gd[:,0]]
    vector=attract+static+boundary+dynamic+mandatory_static+mandatory_dynamic+directional;direction=unit(vector)
    turn=(np.degrees(np.arctan2(direction[:,1],direction[:,0]))-state['h'][:n]+180)%360-180
    burden=np.clip(np.sum(strength[:n]*relative[:n],axis=1),0,1)
    desired=np.clip(155-30*burden*adynamic/(1+adynamic),state['vmin'][:n],state['vmax'][:n])
    u=np.c_[np.tanh(turn/45),np.tanh((desired-state['v'][:n])/np.maximum(state['increment'][:n],1))]
    parts={key:np.linalg.norm(value,axis=1) for key,value in dict(attraction=attract,static_adaptive=static,boundary=boundary,dynamic_adaptive=dynamic,
        static_mandatory=mandatory_static,dynamic_mandatory=mandatory_dynamic,directional=directional,total_vector=vector).items()}
    return (u[0] if single else u),parts

def bank(state,goals,n):
    """15 bounded controls per aircraft: fixed initial heading target for60s."""
    count=len(PRIMITIVES);p=np.broadcast_to(state['p'][:n],(count,n,2)).copy();h=np.broadcast_to(state['h'][:n],(count,n)).copy();v=np.broadcast_to(state['v'][:n],(count,n)).copy()
    target=h+PRIMITIVES[:,0,None]*45;paths=[p.copy()];commands=[];durations=[];alive=np.ones_like(h,bool)
    for k in range(6):
        u=np.stack([np.clip((target-h+180)%360-180,-45,45)/45,np.broadcast_to(PRIMITIVES[:,1,None],h.shape)],-1);u[~alive]=0
        q,hh,vv,dt=advance(p,h,v,u,state['increment'][:n],state['vmin'][:n],state['vmax'][:n],goals)
        dt[~alive]=0;q[~alive]=p[~alive];commands.append(u);durations.append(dt);paths.append(q.copy());alive &= np.linalg.norm(q-goals,axis=-1)>5000+1e-7;p,h,v=q,hh,vv
    return np.stack(paths,2),np.stack(durations,2),np.stack(commands,2)

def arrays(plans,ids):return np.array([plans[a]['path'] for a in ids]),np.array([plans[a]['durations'] for a in ids]),np.array([plans[a]['commands'] for a in ids])
def plans_from_arrays(p,dt,u,ids):return {a:dict(path=p[i],durations=dt[i],commands=u[i],captured=bool(dt[i].sum()<60-1e-7)) for i,a in enumerate(ids)}

class RiskMixin:
    def field_commands(self,state,pars):return field(self,state,pars,False)[0]
    def field_command(self,state,pars):return field(self,state,pars,True)[0]
    def metrics(self,paths,dt,commands,state,pars):
        """Vectorized exact straight-segment occupancy/CPA; sampled risk integrals."""
        q,n,k=dt.shape;start=paths[:,:,:-1];end=paths[:,:,1:];mid=(start+end)/2
        inside=occupancy(start,end,self.geo.obstacle);outside=1-occupancy(start,end,self.geo.sector)
        ds=signed(mid,self.geo.obstacle);db=signed(mid,self.geo.sector,True)
        restricted=(inside*dt).sum((1,2));out=(outside*dt).sum((1,2));penetration=(np.maximum(0,-ds/3000)**2*dt).sum((1,2))
        initial_depth=np.maximum(0,-signed(state['p'][:n],self.geo.obstacle));enddepth=np.maximum(0,-signed(paths[:,:,-1],self.geo.obstacle))
        sample=start[:,:,:,None,:]+np.linspace(0,1,5)[None,None,None,:,None]*(end-start)[:,:,:,None,:]
        maxdepth=np.maximum(0,-signed(sample,self.geo.obstacle)).max((2,3))
        static_per=(inside*dt).sum(2)
        recover=(initial_depth>0)[None]&(enddepth<initial_depth[None]-1e-6)&(maxdepth<=initial_depth[None]+1e-6)
        static_ok=np.all((static_per<=1e-7)|recover,axis=1)
        allpaths=paths;alldt=dt
        if self.single:
            intr=state['p'][None,1:,None,:]+np.arange(7)[None,None,:,None]*10*state['velocity'][None,1:,None,:]
            allpaths=np.concatenate([paths,np.broadcast_to(intr,(q,*intr.shape[1:]))],1);alldt=np.concatenate([dt,np.full((q,len(state['ids'])-1,6),10.)],1)
            ii=np.zeros(len(state['ids'])-1,int);jj=np.arange(1,len(state['ids']))
        else:ii,jj=np.triu_indices(n,1)
        minimum=np.full(q,np.inf);coll=np.zeros(q);sev=np.zeros(q);buff=np.zeros(q);adaptive=np.zeros(q)
        if len(ii):
            elapsed=np.minimum(alldt[:,ii],alldt[:,jj]);r=allpaths[:,ii,:-1]-allpaths[:,jj,:-1]
            vi=np.diff(allpaths[:,ii],axis=2)/np.maximum(alldt[:,ii,:,None],1e-12);vj=np.diff(allpaths[:,jj],axis=2)/np.maximum(alldt[:,jj,:,None],1e-12);vel=vi-vj
            aa=(vel*vel).sum(-1);bb=(r*vel).sum(-1);rr=(r*r).sum(-1)
            tc=np.clip(-bb/np.maximum(aa,1e-24),0,elapsed);distance=np.linalg.norm(r+tc[...,None]*vel,axis=-1)
            minimum=np.where(elapsed>1e-9,distance,np.inf).min((1,2))
            discriminant=bb*bb-aa*(rr-D*D);root=np.sqrt(np.maximum(0,discriminant));lo=np.maximum(0,(-bb-root)/np.maximum(aa,1e-24));hi=np.minimum(elapsed,(-bb+root)/np.maximum(aa,1e-24))
            duration=np.where(aa<1e-24,np.where(rr<D*D,elapsed,0),np.where(discriminant>0,np.maximum(0,hi-lo),0));coll=duration.sum((1,2))
            frac=np.array([.1127016654,.5,.8872983346]);weights=np.array([5/18,8/18,5/18]);d=np.linalg.norm(r[:,:,:,None]+elapsed[:,:,:,None,None]*frac[None,None,None,:,None]*vel[:,:,:,None],axis=-1)
            sev=(np.maximum(0,1-d/D)**2@weights*elapsed).sum((1,2));buff=(np.maximum(0,1-d/self.conf['buffer'])**2@weights*elapsed).sum((1,2))
            traffic=(np.maximum(0,1-(d-D)/(D/2))@weights*elapsed).sum(2)
            pairweight=np.full(len(ii),2*pars[1]) if self.single else 2*(pars[ii,0]*pars[jj,1]+pars[jj,0]*pars[ii,1])/np.maximum(pars[ii,1]+pars[jj,1],1e-12)
            adaptive=(traffic*pairweight).sum(1)*self.conf['dynamic']
        alpha=np.array([pars[0]]) if self.single else pars[:,0]
        static=(np.maximum(0,1-ds/3000)*dt*alpha[None,:,None]).sum((1,2))*self.conf['static']
        boundary=(np.maximum(0,1-db/5000)*dt).sum((1,2))
        terminal=np.zeros(q)
        for i,a in enumerate(state['ids'][:n]):terminal+=np.where(dt[:,i].sum(1)<60-1e-7,0,self.values[a](paths[:,i,-1]))
        mandatory_static=M_STATIC*restricted+PENETRATION*penetration;mandatory_dynamic=M_DYNAMIC*coll+SEVERITY*sev+BUFFER_WEIGHT*buff
        objective=terminal+dt.sum((1,2))+static+adaptive+boundary+mandatory_static+mandatory_dynamic
        both=static_ok&(minimum>=self.conf['buffer']-1e-6)&(out<1e-7)
        # Emergency ordering has no learned alpha or priority multiplier.
        exposure=restricted+out+coll+penetration+sev
        return dict(static_ok=static_ok,separation_ok=minimum>=self.conf['buffer']-1e-6,both_ok=both,min_separation=minimum,
            restricted_s=restricted,outside_s=out,collision_s=coll,severity_s=sev,penetration_s=penetration,buffer_s=buff,
            terminal_s=terminal,flight_s=dt.sum((1,2)),static_adaptive=static,dynamic_adaptive=adaptive,boundary=boundary,
            static_mandatory=mandatory_static,dynamic_mandatory=mandatory_dynamic,objective=objective,exposure=exposure,max_depth=maxdepth.max(1),recovery=recover.any(1))
    def keys(self,m):
        if not self.conf['safety']:return [(float(v),) for v in m['objective']]
        return [(int(not m['both_ok'][i]),float(m['exposure'][i]) if not m['both_ok'][i] else 0.,float(m['buffer_s'][i]) if not m['both_ok'][i] else 0.,float(m['objective'][i])) for i in range(len(m['objective']))]
    def execute(self,state,action,commit=True):
        started=time.perf_counter();raw=np.asarray(action)
        pars=np.r_[np.exp(np.log(4)*np.clip(raw[:2],-1,1)),np.clip(raw[2],-1,1)] if self.single else parameters(raw,state)
        proposed=self.proposal(state,pars);pm=self.evaluate(proposed,state) if self.single else evaluate_joint(proposed,self.geo,self.values,60,self.last)
        candidates=[proposed];legacy_metrics=[pm];labels=['field'];chosen=proposed;em=pm;fallback=False
        if pm['any_violation']:
            fallback=True
            if self.single:
                c,_=self.beam.candidates(state,0)
                for j,item in enumerate(c):
                    plan={state['ids'][0]:item};candidates.append(plan);legacy_metrics.append(self.evaluate(plan,state));labels.append(f'beam_alpha_{j}')
                # Preserve original weight-only behavior: only alpha=1 fallback exposed.
                alternative=candidates[1];fm=legacy_metrics[1]
            else:
                self.fallback.priority_policy(copy.deepcopy(state));alternative=copy.deepcopy(self.fallback.selected_plans)
                fm=evaluate_joint(alternative,self.geo,self.values,60,self.last);candidates.append(alternative);legacy_metrics.append(fm);labels.append('D3_fallback')
            if selection_key(fm)<selection_key(pm):chosen=alternative;em=fm
        ids=state['ids'][:1] if self.single else state['ids'];n=len(ids);_,parts=field(self,state,pars,self.single)
        audit={};generated=[]
        if self.conf['penalty']:
            pp,dd,uu=zip(*(arrays(c,ids) for c in candidates));paths=np.array(pp);durations=np.array(dd);commands=np.array(uu)
            # A bounded candidate library is evaluated at every decision; all are official-state predictions.
            bp,bd,bu=bank(state,np.array([self.goals[a] for a in ids]),n)
            paths=np.concatenate([paths,bp]);durations=np.concatenate([durations,bd]);commands=np.concatenate([commands,bu])
            m=self.metrics(paths,durations,commands,state,pars);keys=self.keys(m);best=min(range(len(keys)),key=lambda i:keys[i]);generated.append(m)
            chosen_arrays=(paths[best].copy(),durations[best].copy(),commands[best].copy());bestkey=keys[best]
            # Only expand coordinate designs if the joint library has no feasible option.
            if self.conf['safety'] and not m['both_ok'].any() and n>1:
                for i in range(n):
                    px=np.repeat(chosen_arrays[0][None],15,0);dx=np.repeat(chosen_arrays[1][None],15,0);ux=np.repeat(chosen_arrays[2][None],15,0)
                    px[:,i]=bp[:,i];dx[:,i]=bd[:,i];ux[:,i]=bu[:,i]
                    mm=self.metrics(px,dx,ux,state,pars);kk=self.keys(mm);j=min(range(15),key=lambda j:kk[j]);generated.append(mm)
                    if kk[j]<bestkey:chosen_arrays=(px[j].copy(),dx[j].copy(),ux[j].copy());bestkey=kk[j]
            chosen=plans_from_arrays(*chosen_arrays,ids)
            selected=self.metrics(*(x[None] for x in chosen_arrays),state,pars)
            joined={key:np.concatenate([x[key] for x in generated]) for key in generated[0]}
            assert not (self.conf['safety'] and joined['both_ok'].any() and not selected['both_ok'][0])
            audit=dict(generated_candidates=len(joined['objective']),restricted_safe_candidates=int(joined['static_ok'].sum()),separation_safe_candidates=int(joined['separation_ok'].sum()),both_safe_candidates=int(joined['both_ok'].sum()),
                minimum_candidate_separation_m=float(joined['min_separation'].min()),maximum_candidate_separation_m=float(joined['min_separation'].max()),
                selected_predicted_separation_m=float(selected['min_separation'][0]),selected_predicted_restricted_s=float(selected['restricted_s'][0]),
                selected_predicted_collision_s=float(selected['collision_s'][0]),selected_predicted_outside_s=float(selected['outside_s'][0]),
                emergency=bool(not selected['both_ok'][0]),safer_candidate_rejected=bool(joined['both_ok'].any() and not selected['both_ok'][0]),inside_recovery=bool(selected['recovery'][0]),
                candidate_scope='Joint field/fallback +15 primitive designs; if none feasible, one bounded coordinate pass over15 designs per aircraft. Counts include evaluated duplicates.',
                cost_components={key:float(selected[key][0]) for key in ['terminal_s','flight_s','static_adaptive','dynamic_adaptive','boundary','static_mandatory','dynamic_mandatory','objective']})
        else:
            measured=legacy_metrics[:2] if not self.single else legacy_metrics
            if not self.single and fallback:measured=[pm]+[r['metrics'] for r in self.fallback.last_diagnostics.get('candidates',[]) if r['assignment_available']]
            finite=[r['min_separation'] for r in measured if r['min_separation'] is not None]
            audit=dict(generated_candidates=len(measured),restricted_safe_candidates=sum(r['restricted_s']<1e-7 for r in measured),separation_safe_candidates=sum(r['collision_duration_s']<1e-7 for r in measured),
                both_safe_candidates=sum(not r['any_violation'] for r in measured),minimum_candidate_separation_m=min(finite,default=np.inf),maximum_candidate_separation_m=max(finite,default=np.inf),
                selected_predicted_separation_m=em['min_separation'],selected_predicted_restricted_s=em['restricted_s'],selected_predicted_collision_s=em['collision_duration_s'],selected_predicted_outside_s=em['outside_s'],
                emergency=bool(em['any_violation']),safer_candidate_rejected=bool(any(not m['any_violation'] for m in measured) and em['any_violation']),inside_recovery=False,
                candidate_scope='Available legacy field/beam/D3 evaluated designs; weight-only execution preserves original fallback exposure and selection.',
                cost_components={key:em[key] for key in ['remaining_global_value_s','active_flight_time_s','obstacle_energy','boundary_energy','directed_traffic_energy','unsafe_exposure_s','unsafe_duration_s']})
        pre=np.array([proposed[a]['commands'][0] for a in ids]);post=np.array([chosen[a]['commands'][0] for a in ids]);changed=np.any(np.abs(pre-post)>1e-7,axis=1)
        if commit:
            self.previous=dict(zip(ids,(pars[None] if self.single else pars).copy()));self.last=dict(zip(ids,post.copy()));self.fallback.previous_commands=copy.deepcopy(self.last)
        return chosen,dict(parameters=pars[None] if self.single else pars,proposed_commands=pre,executed_commands=post,override=bool(changed.any()),override_aircraft_fraction=float(changed.mean()),fallback_called=fallback,
            decision_s=time.perf_counter()-started,audit=audit,field_components={k:v.tolist() for k,v in parts.items()},predicted_first_positions={a:chosen[a]['path'][1].copy() for a in ids})

class RiskSA(RiskMixin,SingleController):single=True
class RiskMA(RiskMixin,ContinuousController):single=False
