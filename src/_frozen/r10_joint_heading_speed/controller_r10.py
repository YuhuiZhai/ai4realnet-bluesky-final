"""Joint native-bounded heading/speed libraries and bounded all-pair search.

All families share the R7 objective at the same horizon. No explicit passage
ordering is imposed. Fixed/PPO shadow scoring uses identical stored candidates.
"""
import r10_boot
import copy,time
import numpy as np
from horizon_controller import HorizonMixin,HorizonSA,HorizonMA
from risk_controller import arrays,plans_from_arrays
from continuous import unit,parameters
from controller_r9 import pair_diagnostics
from speed_model import step,target_action,LOW,HIGH,CRUISE

BUFFER=11000.;GUARD=2.;MAX_CANDIDATES=256;COSTS=['terminal_s','flight_s','static_adaptive','dynamic_adaptive','boundary','static_mandatory','dynamic_mandatory','terminal_turning_reserve','terminal_future_risk']

def decode(raw,state,single):
    raw=np.asarray(raw)
    return np.r_[np.exp(np.log(4)*np.clip(raw[:2],-1,1)),np.clip(raw[2],-1,1)] if single else parameters(raw,state)

class R10Mixin:
    def initialize_r10(self,variant,horizon):
        self.r10_variant=variant;self.r10_horizon=horizon;self.commitments={};self.commit_until=0.
        self.joint_rows=[];self.maneuver_rows=[];self.shadow_rows=[];self.r10_predictions=[];self.r10_shadow_action=None
        self.r10_totals=dict(decisions=0,generated=0,truncated=0,overruns=0,shadow_probes=0)

    def nominal(self,p,ids):
        grad=np.zeros_like(p);eps=150.
        for i,a in enumerate(ids):
            x=p[...,i,:];grad[...,i,0]=(self.values[a](x+[eps,0])-self.values[a](x-[eps,0]))/(2*eps);grad[...,i,1]=(self.values[a](x+[0,eps])-self.values[a](x-[0,eps]))/(2*eps)
        direct=np.array([self.goals[a] for a in ids])-p;direction=unit(-grad);zero=np.linalg.norm(grad,axis=-1)<1e-10;direction[zero]=unit(direct)[zero]
        return np.degrees(np.arctan2(direction[...,1],direction[...,0]))

    def library(self,state,baseline,pars):
        ids=state['ids'][:1] if self.single else state['ids'];n=len(ids);now=state['time'];H=self.r10_horizon;K=H//10
        self.horizon=H;fieldplan=self.proposal(state,pars)
        raw0=arrays(baseline,ids)[2];raw1=arrays(fieldplan,ids)[2];nav0=self.nominal(state['p'][:n][None],ids)[0]
        modes=[('spatial','R7',0,0,None,0),('hybrid','field',0,0,None,0),
          ('temporal','nav_maintain',0,0,None,0),('temporal','nav_accelerate',0,0,HIGH,0),('temporal','nav_cruise',0,0,CRUISE,0),
          ('temporal','nav_130',0,0,130.,0),('temporal','nav_110',0,0,110.,0),('temporal','nav_90',0,0,90.,0),
          ('temporal','brake_hold_recover',0,0,110.,90),('temporal','hold_heading_brake',0,60,110.,90)]
        modes += [('spatial',f'spatial_{offset:+}',offset,60,None,0) for offset in [-20,20,-45,45,-70,70]]
        modes += [('hybrid',f'hybrid_{offset:+}_{target:g}',offset,60,target,90) for offset,target in [(-15,130),(15,130),(-30,110),(30,110),(-45,90),(45,90)]]
        specs=[]
        for family,label,offset,release,target,recover in modes:
            per=[]
            for i,a in enumerate(ids):
                per.append(dict(family=family,label=label,heading_kind='hold' if label=='hold_heading_brake' else 'offset' if offset else 'nav',heading_target=float(state['h'][i] if label=='hold_heading_brake' else nav0[i]+offset),heading_release=now+release,target=float(state['v'][i] if target is None else target),speed_release=now+recover if recover else now+H,after=float(CRUISE if recover else state['v'][i] if target is None else target)))
            specs.append(per)
        persistent=[]
        for i,a in enumerate(ids):
            previous=self.commitments.get(a)
            persistent.append(copy.deepcopy(previous) if previous and max(previous['heading_release'],previous['speed_release'])+30>now else copy.deepcopy(specs[0][i]))
        specs.append(persistent)
        q=len(specs);p=np.broadcast_to(state['p'][:n],(q,n,2)).copy();h=np.broadcast_to(state['h'][:n],(q,n)).copy();v=np.broadcast_to(state['v'][:n],(q,n)).copy();alive=np.ones((q,n),bool);goals=np.array([self.goals[a] for a in ids]);paths=[p.copy()];dur=[];commands=[];nav=np.broadcast_to(nav0,(q,n)).copy()
        headings=np.array([[x['heading_target'] for x in s] for s in specs]);heading_release=np.array([[x['heading_release'] for x in s] for s in specs]);offset_mode=np.array([[x['heading_kind']!='nav' for x in s] for s in specs]);targets=np.array([[x['target'] for x in s] for s in specs]);speed_release=np.array([[x['speed_release'] for x in s] for s in specs]);after=np.array([[x['after'] for x in s] for s in specs])
        for k in range(K):
            if k%3==0:nav=self.nominal(p,ids)
            target=np.where(offset_mode&(now+10*k<heading_release),headings,nav);uh=np.clip((target-h+180)%360-180,-45,45)/45
            us=target_action(v,np.where(now+10*k<speed_release,targets,after));u=np.stack([uh,us],-1)
            # Preserve complete original short-horizon R7 controls, extending its
            # future by global navigation; the immediate fallback is unchanged.
            if k<raw0.shape[1]:u[0]=raw0[:,k]
            else:u[0,:,1]=raw0[:,-1,1]
            if k<raw1.shape[1]:u[1]=raw1[:,k]
            for i,spec in enumerate(persistent):
                if spec['label']=='R7':u[-1,i]=u[0,i]
            u[~alive]=0;pos,hh,vv,dt=step(p,h,v,u,goals);dt[~alive]=0;pos[~alive]=p[~alive]
            commands.append(u);dur.append(dt);paths.append(pos.copy());alive &= np.linalg.norm(pos-goals,axis=-1)>5000+1e-7;p,h,v=pos,hh,vv
        return np.stack(paths,2),np.stack(dur,2),np.stack(commands,2),specs

    def evaluate_joint_arrays(self,p,d,u,state,pars):
        self.horizon=self.r10_horizon;m=self.metrics(p,d,u,state,pars);diag=pair_diagnostics(p,d,self.single,state)
        m['horizon_safe']=m['both_ok'].copy();m['terminal_minimum_m']=diag['tail_min'];m['both_ok'] &= diag['tail_min']>=BUFFER-1e-6
        return m,diag

    def execute(self,state,action,commit=True):
        started=time.perf_counter();record=self.record_predictions;self.record_predictions=False
        original,detail=HorizonMixin.execute(self,state,action,commit=False);self.record_predictions=record
        original_detail=copy.deepcopy(detail);pars=decode(action,state,self.single);ids=list(original);n=len(ids);now=float(state['time'])
        self.horizon=self.r10_horizon;truncated=False;cap_hit=False
        if time.perf_counter()-started>1.6:
            return self.finish_r10(state,original,detail,original_detail,started,[],[],[],None,True,False,commit)
        bp,bd,bu,specs=self.library(state,original,pars);M=len(bp);chunks=[];choices=[]
        def evaluate(designs):
            nonlocal truncated,cap_hit
            available=MAX_CANDIDATES-len(choices)
            if len(designs)>available:designs=designs[:available];cap_hit=True;truncated=True
            if not len(designs):return None
            x=np.array(designs,int);p=bp[x,np.arange(n)[None,:]];d=bd[x,np.arange(n)[None,:]];u=bu[x,np.arange(n)[None,:]]
            m,diag=self.evaluate_joint_arrays(p,d,u,state,pars);offset=len(choices);choices.extend(x.tolist());chunks.append(m)
            j=min(range(len(x)),key=lambda j:self.key(m,j));return (self.key(m,j),x[j].copy(),offset+j,diag)
        initial=evaluate([np.full(n,k,int) for k in range(M)]);bestkey,bestchoice,bestindex,initial_diag=initial
        # Bounded complementary designs for conflict pairs; no passage order is
        # mandated. Every combination is checked against all active aircraft.
        relevant=np.flatnonzero((initial_diag['minimum'][0]<14000)&(initial_diag['time'][0]>0));relevant=sorted(relevant,key=lambda e:initial_diag['minimum'][0,e])[:4]
        pairdesigns=[]
        for edge in relevant:
            i,j=int(initial_diag['ii'][edge]),int(initial_diag['jj'][edge])
            if j>=n:continue
            for a,b in [(3,8),(8,3),(16,17),(17,16),(10,8),(8,11)]:
                z=bestchoice.copy();z[i]=a;z[j]=b;pairdesigns.append(z)
        if pairdesigns and time.perf_counter()-started<1.65:
            result=evaluate(pairdesigns)
            if result and result[0]<bestkey:bestkey,bestchoice,bestindex,_=result
        elif pairdesigns:truncated=True
        affected={i for e in relevant for i in [int(initial_diag['ii'][e]),int(initial_diag['jj'][e])]} if relevant else set()
        affected={i for i in affected if i<n}
        # Include navigation/static avoidance; candidate score is always joint.
        order=sorted(range(n),key=lambda i:(i not in affected,-abs(original_detail['executed_commands'][i,0]),i))
        for i in order:
            if time.perf_counter()-started>1.65 or len(choices)>=MAX_CANDIDATES:truncated=True;break
            designs=np.repeat(bestchoice[None],M,0);designs[:,i]=np.arange(M);result=evaluate(designs)
            if result and result[0]<bestkey:bestkey,bestchoice,bestindex,_=result
        m={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]};choice=np.array(choices,int)
        # Short commitment/hysteresis applies only while the full joint path is safe.
        persistent=M-1
        if self.commitments and m['both_ok'][persistent] and m['both_ok'][bestindex] and (now<self.commit_until or m['objective'][persistent]<=m['objective'][bestindex]+3):
            bestindex=persistent;bestchoice=choice[bestindex]
        assert not m['both_ok'].any() or m['both_ok'][bestindex]
        p=bp[bestchoice,np.arange(n)];d=bd[bestchoice,np.arange(n)];u=bu[bestchoice,np.arange(n)];chosen=plans_from_arrays(p,d,u,ids)
        for a in ids:chosen[a]['captured']=bool(chosen[a]['durations'].sum()<self.r10_horizon-1e-7)
        shadow=None
        if int(now)%100==0 and self.r10_shadow_action is not None:
            if time.perf_counter()-started<1.2:
                cp=bp[choice,np.arange(n)[None,:]];cd=bd[choice,np.arange(n)[None,:]];cu=bu[choice,np.arange(n)[None,:]]
                neutral=decode(np.zeros_like(action),state,self.single);learned=decode(self.r10_shadow_action,state,self.single)
                fm,_=self.evaluate_joint_arrays(cp,cd,cu,state,neutral);lm,_=self.evaluate_joint_arrays(cp,cd,cu,state,learned)
                fi=min(range(len(choice)),key=lambda j:self.key(fm,j));li=min(range(len(choice)),key=lambda j:self.key(lm,j))
                fr=sorted(range(len(choice)),key=lambda j:self.key(fm,j));lr=sorted(range(len(choice)),key=lambda j:self.key(lm,j));fa=cu[fi,:,0];la=cu[li,:,0]
                ffield=np.atleast_2d(self.field(state,neutral)[0]);lfield=np.atleast_2d(self.field(state,learned)[0])
                shadow=dict(time=now,candidates=len(choice),fixed_best=fi,ppo_best=li,selected=bestindex,best_index_differs=fi!=li,action_differs=bool(np.any(abs(fa-la)>1e-6)),heading_action_difference=float(abs(fa[:,0]-la[:,0]).max()),speed_action_difference=float(abs(fa[:,1]-la[:,1]).max()),rank_positions_changed_pct=float(100*np.mean(np.array(fr)!=np.array(lr))),fixed_best_is_safe=bool(fm['both_ok'][fi]),ppo_best_is_safe=bool(lm['both_ok'][li]),safety_determined=not bool(fm['both_ok'].any()),fixed_objective_best=float(fm['objective'][fi]),ppo_objective_best=float(lm['objective'][li]),field_action_difference=float(abs(ffield-lfield).max()),neutral_parameters=neutral,ppo_parameters=learned,fixed_ranking=fr,ppo_ranking=lr,fixed_objectives=fm['objective'],ppo_objectives=lm['objective'],candidate_choices=choice)
                self.shadow_rows.append(shadow);self.r10_totals['shadow_probes']+=1
            else:shadow=dict(time=now,skipped='runtime_guard')
        candidates=[]
        for j,design in enumerate(choice):
            reasons=[]
            for condition,label in [(not m['static_ok'][j],'restricted_region'),(not m['separation_ok'][j],'separation_buffer'),(m['outside_s'][j]>1e-7 and not m['reentry'][j],'sector'),(m['terminal_minimum_m'][j]<BUFFER,'terminal_conflict')]:
                if condition:reasons.append(label)
            candidates.append(dict(index=j,selected=j==bestindex,choices=design,families=[specs[k][i]['family'] for i,k in enumerate(design)],labels=[specs[k][i]['label'] for i,k in enumerate(design)],safe=bool(m['both_ok'][j]),infeasibility=reasons,minimum_separation_m=float(m['min_separation'][j]),terminal_minimum_m=float(m['terminal_minimum_m'][j]),objective=float(m['objective'][j]),restricted_s=float(m['restricted_s'][j]),outside_s=float(m['outside_s'][j]),collision_s=float(m['collision_s'][j]),components={k:float(m[k][j]) for k in COSTS}))
        selected_specs=[copy.deepcopy(specs[k][i]) for i,k in enumerate(bestchoice)]
        if commit:
            self.commitments={a:s for a,s in zip(ids,selected_specs) if s['label'] not in ['R7','field']}
            if bestindex!=persistent:self.commit_until=now+30
        detail['audit'].update(generated_candidates=len(choice),restricted_safe_candidates=int(m['static_ok'].sum()),separation_safe_candidates=int(m['separation_ok'].sum()),both_safe_candidates=int(m['both_ok'].sum()),minimum_candidate_separation_m=float(m['min_separation'].min()),maximum_candidate_separation_m=float(m['min_separation'].max()),selected_predicted_separation_m=float(m['min_separation'][bestindex]),selected_predicted_restricted_s=float(m['restricted_s'][bestindex]),selected_predicted_collision_s=float(m['collision_s'][bestindex]),selected_predicted_outside_s=float(m['outside_s'][bestindex]),emergency=bool(not m['both_ok'][bestindex]),safer_candidate_rejected=False,horizon_s=self.r10_horizon,cpa_horizon_s=self.r10_horizon,runtime_expansion_skipped=bool(truncated),terminal_conflict_minimum_m=float(m['terminal_minimum_m'][bestindex]),cost_components={k:float(m[k][bestindex]) for k in COSTS+['objective']})
        return self.finish_r10(state,chosen,detail,original_detail,started,candidates,selected_specs,bestchoice,shadow,truncated,cap_hit,commit)

    def finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit):
        ids=list(chosen);post=np.array([chosen[a]['commands'][0] for a in ids]);pars=np.array(detail['parameters']);changed=np.any(abs(post-detail['proposed_commands'])>1e-7,axis=1)
        if commit:self.previous=dict(zip(ids,pars.copy()));self.last=dict(zip(ids,post.copy()));self.fallback.previous_commands=copy.deepcopy(self.last)
        if not specs:specs=[dict(family='spatial',label='R7_runtime_guard') for a in ids]
        elapsed=time.perf_counter()-started;detail.update(executed_commands=post,override=bool(changed.any()),override_aircraft_fraction=float(changed.mean()),decision_s=elapsed,predicted_first_positions={a:chosen[a]['path'][1].copy() for a in ids})
        self.r10_totals['decisions']+=1;self.r10_totals['generated']+=len(candidates);self.r10_totals['truncated']+=bool(truncated);self.r10_totals['overruns']+=elapsed>GUARD
        for i,(a,spec) in enumerate(zip(ids,specs)):
            baseline=original['executed_commands'][i];replaced=abs(baseline[0])>=.3 and abs(post[i,0])<=abs(baseline[0])-.2 and abs(post[i,1]-baseline[1])>=.2
            self.maneuver_rows.append(dict(time=state['time'],agent=a,family=spec['family'],label=spec['label'],executed_heading_action=post[i,0],executed_speed_action=post[i,1],baseline_heading_action=baseline[0],baseline_speed_action=baseline[1],replaces_substantial_R7_turn=bool(replaced),alpha=pars[i,0],second_parameter=pars[i,1],beta=pars[i,2],predicted_minimum_separation_m=detail['audit']['selected_predicted_separation_m'],predicted_remaining_cost=detail['audit']['cost_components']['objective']))
        self.joint_rows.append(dict(time=state['time'],variant=self.r10_variant,horizon=self.r10_horizon,ids=ids,candidates=candidates,selected_specs=specs,generated=len(candidates),admissible=sum(x['safe'] for x in candidates),truncated=truncated,cap_hit=cap_hit,overrun=elapsed>GUARD,total_seconds=elapsed,baseline_seconds=original['decision_s'],fallback_to_R7=bool(np.allclose(post,original['executed_commands'])),runtime_fallback=not bool(candidates),shadow=shadow is not None and not shadow.get('skipped'),commit_until=self.commit_until))
        if self.record_predictions and int(state['time'])%30==0:self.r10_predictions.append(dict(time=state['time'],horizon=self.r10_horizon,plans=copy.deepcopy(chosen),families=[x['family'] for x in specs],audit=copy.deepcopy(detail['audit'])))
        self.record(chosen,state,detail)
        return chosen,detail

class R10SA(R10Mixin,HorizonSA):pass
class R10MA(R10Mixin,HorizonMA):pass
