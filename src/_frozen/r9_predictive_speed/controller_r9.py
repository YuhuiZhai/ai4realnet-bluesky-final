"""Bounded speed-only schedules over R7 headings, with optional passage ordering."""
import r9_boot
import copy,time
import numpy as np
from horizon_controller import HorizonMixin,HorizonSA,HorizonMA
from risk_controller import arrays,plans_from_arrays
from continuous import unit
from speed_model import step,target_action,profile,LOW,HIGH,CRUISE

BUFFER=11000.;NATIVE=9260.;MAX_CANDIDATES=96;GUARD=2.

def pair_diagnostics(paths,durations,single,state,tail=60.):
    """Exact continuous CPA on each predicted straight segment, all active pairs."""
    q,n,k=durations.shape;p=paths;dt=durations
    if single:
        intr=state['p'][None,1:,None]+np.arange(k+1)[None,None,:,None]*10*state['velocity'][None,1:,None]
        p=np.concatenate([p,np.broadcast_to(intr,(q,*intr.shape[1:]))],1)
        dt=np.concatenate([dt,np.full((q,len(state['ids'])-1,k),10.)],1)
        ii=np.zeros(len(state['ids'])-1,int);jj=np.arange(1,len(state['ids']))
    else:ii,jj=np.triu_indices(n,1)
    if not len(ii):return dict(ii=ii,jj=jj,minimum=np.empty((q,0)),time=np.empty((q,0)),region=np.empty((q,0,2)),passage_i=np.empty((q,0)),passage_j=np.empty((q,0)),tail_min=np.full(q,np.inf))
    elapsed=np.minimum(dt[:,ii],dt[:,jj]);r=p[:,ii,:-1]-p[:,jj,:-1]
    vi=np.diff(p[:,ii],axis=2)/np.maximum(dt[:,ii,:,None],1e-12);vj=np.diff(p[:,jj],axis=2)/np.maximum(dt[:,jj,:,None],1e-12);dv=vi-vj
    tc=np.clip(-np.sum(r*dv,-1)/np.maximum(np.sum(dv*dv,-1),1e-12),0,elapsed)
    distance=np.where(elapsed>1e-8,np.linalg.norm(r+tc[...,None]*dv,axis=-1),np.inf)
    ix=distance.argmin(2);qq=np.arange(q)[:,None];pp=np.arange(len(ii))[None]
    minimum=distance[qq,pp,ix];seconds=10*ix+tc[qq,pp,ix]
    pi=p[:,ii,:-1]+tc[...,None]*vi;pj=p[:,jj,:-1]+tc[...,None]*vj
    region=(pi[qq,pp,ix]+pj[qq,pp,ix])/2
    # Passage time is closest approach to the conflict region, not a safety test.
    ti=np.argmin(np.linalg.norm(p[:,ii]-region[:,:,None],axis=-1),axis=-1)*10.
    tj=np.argmin(np.linalg.norm(p[:,jj]-region[:,:,None],axis=-1),axis=-1)*10.
    live=dt.sum(2)>=10*k-1e-6;rr=p[:,ii,-1]-p[:,jj,-1];vv=vi[:,:,-1]-vj[:,:,-1]
    tt=np.clip(-np.sum(rr*vv,-1)/np.maximum(np.sum(vv*vv,-1),1e-12),0,tail)
    taildist=np.linalg.norm(rr+tt[...,None]*vv,axis=-1)
    active=live[:,ii]&live[:,jj];taildist=np.where(active,taildist,np.inf)
    return dict(ii=ii,jj=jj,minimum=minimum,time=seconds,region=region,passage_i=ti,passage_j=tj,tail_min=taildist.min(1))

def components(n,edges):
    groups=[];left=set(i for edge in edges for i in edge)
    while left:
        g={min(left)}
        while True:
            new=g|{j for a,b in edges for i,j in [(a,b),(b,a)] if i in g}
            if new==g:break
            g=new
        groups.append(sorted(g));left-=g
    return groups

def cyclic(edges):
    nodes={i for edge in edges for i in edge};incoming={i:0 for i in nodes}
    for i,j in edges:incoming[j]+=1
    ready=[i for i in nodes if incoming[i]==0];removed=0
    while ready:
        i=ready.pop();removed+=1
        for a,b in edges:
            if a==i:
                incoming[b]-=1
                if incoming[b]==0:ready.append(b)
    return removed<len(nodes)

def passage(path,duration,region):
    """Continuous closest passage to a fixed region on active predicted segments."""
    start=path[...,:-1,:];delta=np.diff(path,axis=-2)
    fraction=np.clip(np.sum((region-start)*delta,axis=-1)/np.maximum(np.sum(delta*delta,axis=-1),1e-12),0,1)
    distance=np.linalg.norm(start+fraction[...,None]*delta-region,axis=-1)
    distance=np.where(duration>1e-8,distance,np.inf);ix=distance.argmin(axis=-1)
    selected=np.take_along_axis(distance,ix[...,None],axis=-1)[...,0]
    frac=np.take_along_axis(fraction,ix[...,None],axis=-1)[...,0];dt=np.take_along_axis(duration,ix[...,None],axis=-1)[...,0]
    return 10*ix+frac*dt,selected

def order_feasibility(paths,durations,schedules_orders,state,single):
    """An order hypothesis is eligible only when its predicted paths realize it.

    Passage differences do not certify safety: the unchanged continuous all-pair
    separation/occupancy evaluator must independently accept the candidate.
    """
    result=np.ones(len(paths),bool);n=paths.shape[1];ids=state['ids'];K=durations.shape[-1]
    for q,orders in enumerate(schedules_orders):
        for order in orders:
            if order['lead'] not in ids or order['follow'] not in ids:continue
            info=[]
            for agent in [order['lead'],order['follow']]:
                i=ids.index(agent)
                if i<n:p=paths[q,i];dt=durations[q,i]
                else:p=state['p'][i]+np.arange(K+1)[:,None]*10*state['velocity'][i];dt=np.full(K,10.)
                t,d=passage(p,dt,np.array(order['region']));info.append((float(t),float(d)))
            # Reject merely postponing the follower outside the modeled window.
            result[q] &= info[0][0]+1<info[1][0] and info[1][0]<10*K-1 and max(info[0][1],info[1][1])<=1.5*BUFFER
    return result

class R9Mixin:
    def initialize_r9(self,variant,horizon):
        self.r9_variant=variant;self.r9_horizon=int(horizon);self.commitments={};self.commit_until=0.;self.order_commitments=[]
        self.coordination_rows=[];self.schedule_rows=[];self.long_predictions=[];self.event_first={};self.event_last={};self.last_conflict_time=-1e9
        self.r9_totals=dict(candidates=0,truncated=0,adoptions=0,schedule_overrides=0)

    def rollout(self,state,baseline,schedules):
        """Same R7 heading targets for A/B/C; navigation-value gradient extension."""
        n=1 if self.single else len(state['ids']);ids=state['ids'][:n];q=len(schedules);K=self.r9_horizon//10
        p=np.broadcast_to(state['p'][:n],(q,n,2)).copy();h=np.broadcast_to(state['h'][:n],(q,n)).copy();v=np.broadcast_to(state['v'][:n],(q,n)).copy()
        alive=np.ones((q,n),bool);goals=np.array([self.goals[a] for a in ids]);paths=[p.copy()];dur=[];commands=[]
        baseu=np.array([baseline[a]['commands'] for a in ids]);baseh=state['h'][:n].copy();basev=state['v'][:n].copy();heading_targets=[]
        from calibrated_predictor import TURN_CONSTANT
        for k in range(baseu.shape[1]):
            baseh+=np.clip(baseu[:,k,0]*45,-TURN_CONSTANT/np.maximum(basev,1),TURN_CONSTANT/np.maximum(basev,1));heading_targets.append(baseh.copy())
            basev=np.clip(basev+baseu[:,k,1]*state['increment'][:n],state['vmin'][:n],state['vmax'][:n])
        target=h.copy()
        for k in range(K):
            if k<len(heading_targets):target=np.broadcast_to(heading_targets[k],h.shape)
            elif k==len(heading_targets) or k%3==0:
                grad=np.zeros_like(p);eps=150.
                for i,a in enumerate(ids):
                    x=p[:,i];grad[:,i,0]=(self.values[a](x+[eps,0])-self.values[a](x-[eps,0]))/(2*eps);grad[:,i,1]=(self.values[a](x+[0,eps])-self.values[a](x-[0,eps]))/(2*eps)
                direction=unit(-grad);zero=np.linalg.norm(grad,axis=-1)<1e-12;direction[zero]=unit(np.broadcast_to(goals,p.shape)-p)[zero]
                target=np.degrees(np.arctan2(direction[...,1],direction[...,0]))
            us=np.broadcast_to(baseu[:,min(k,baseu.shape[1]-1),1],(q,n)).copy()
            for b,schedule in enumerate(schedules):
                for i,pr in schedule.items():
                    desired=pr['target'] if state['time']+10*k<pr['release'] else pr['after'];us[b,i]=target_action(v[b,i],desired)
            uh=np.clip((target-h+180)%360-180,-45,45)/45
            if k==0:uh=np.broadcast_to(baseu[:,0,0],(q,n)).copy()
            u=np.stack([uh,us],-1);u[~alive]=0
            pos,hh,vv,dt=step(p,h,v,u,goals);dt[~alive]=0;pos[~alive]=p[~alive]
            paths.append(pos.copy());dur.append(dt);commands.append(u);alive &= np.linalg.norm(pos-goals,axis=-1)>5000+1e-7;p,h,v=pos,hh,vv
        return np.stack(paths,2),np.stack(dur,2),np.stack(commands,2)

    def evaluate_long(self,state,pars,baseline,schedules):
        p,dt,u=self.rollout(state,baseline,schedules);self.horizon=self.r9_horizon
        m=self.metrics(p,dt,u,state,pars);pairs=pair_diagnostics(p,dt,self.single,state)
        m['horizon_safe']=m['both_ok'].copy();m['terminal_conflict_minimum_m']=pairs['tail_min'];m['both_ok'] &= pairs['tail_min']>=BUFFER-1e-6
        # Preserve the baseline short-horizon safety gate before considering benefit.
        K=self.options['horizon']//10;self.horizon=self.options['horizon']
        short=self.metrics(p[:,:,:K+1],dt[:,:,:K],u[:,:,:K],state,pars);self.horizon=self.r9_horizon
        m['short_safe']=short['both_ok'];m['short_exposure']=short['exposure']
        return p,dt,u,m,pairs

    def execute(self,state,action,commit=True):
        started=time.perf_counter();self._intended_before=copy.deepcopy(self.commitments);self._cycle_detected=False;record=self.record_predictions;self.record_predictions=False
        baseline,detail=HorizonMixin.execute(self,state,action,commit=False);self.record_predictions=record
        original_detail=copy.deepcopy(detail);n=len(baseline);ids=state['ids'][:n];pars=np.array(detail['parameters']);pars=pars[0] if self.single else pars
        now=float(state['time']);truncated=False;labels=['R7'];schedules=[{}];orders=[[]]
        carried={i:copy.deepcopy(self.commitments[a]) for i,a in enumerate(ids) if a in self.commitments and self.commitments[a]['release']+60>now}
        if time.perf_counter()-started>1.6:
            return self.finish(state,baseline,detail,original_detail,started,[],{},'R7_runtime_guard',True,[],0,commit)
        p,dt,u,m,diag=self.evaluate_long(state,pars,baseline,[{}]);base_prediction=(p,dt,u,m,diag)
        relevant=np.flatnonzero((diag['minimum'][0]<BUFFER+3000)&(diag['time'][0]>0))
        relevant=sorted(relevant,key=lambda x:(diag['minimum'][0,x],diag['time'][0,x]))[:8]
        edges=[(int(diag['ii'][e]),int(diag['jj'][e])) for e in relevant]
        if edges:self.last_conflict_time=now
        if not edges and (not carried or now-self.last_conflict_time>30):
            self.commitments={};self.order_commitments=[]
            return self.finish(state,baseline,detail,original_detail,started,[],{},'R7_no_conflict',False,[],1,commit)
        if carried:schedules.append(carried);labels.append('persistent');orders.append(self.order_commitments)
        controlled=sorted(set(i for edge in edges for i in edge if i<n))
        earliest=min((diag['time'][0,e] for e in relevant),default=60)
        release=now+min(self.r9_horizon,max(40,float(earliest)+90))
        # Individual candidates, with other schedules fixed; no passage-order search in A.
        for i in controlled:
            for target,label,ret in [(state['v'][i],'maintain',state['v'][i]),(HIGH,'accelerate',HIGH),(150.,'target150',150.),(130.,'target130',130.),(110.,'target110',110.),(90.,'target90',90.),(110.,'brake_hold_recover',CRUISE),(HIGH,'accelerate_pass_return',CRUISE)]:
                s=copy.deepcopy(carried);s[i]=profile(target,release,ret,label);schedules.append(s);labels.append(f'individual:{ids[i]}:{label}');orders.append([])
        priority=np.ones(n) if self.single else pars[:,1]
        cycle_edges=[]
        if self.r9_variant in ['R9-B','R9-C']:
            for e in relevant:
                i,j=int(diag['ii'][e]),int(diag['jj'][e]);region=diag['region'][0,e]
                for lead,follow in [(i,j),(j,i)]:
                    # SA can only change the controlled aircraft; intruders stay CV.
                    for target in [110.,90.]:
                        s=copy.deepcopy(carried);lead_time=float(diag['passage_i'][0,e] if lead==i else diag['passage_j'][0,e])
                        gap=BUFFER*np.sqrt(2)/max(90,float(min(state['v'][i],state['v'][j])))
                        end=now+min(self.r9_horizon,max(40,lead_time+gap+20))
                        if lead<n:s[lead]=profile(HIGH,end,CRUISE,'pass_first')
                        if follow<n:s[follow]=profile(target,end,CRUISE,'yield_then_recover')
                        order=dict(lead=state['ids'][lead],follow=state['ids'][follow],region=region.tolist(),predicted_lead_time=now+lead_time,release=end)
                        schedules.append(s);labels.append(f'pair:{order["lead"]}>{order["follow"]}:{target:g}');orders.append([order])
            if not self.single:
                for group in components(n,edges):
                    arrival={i:min([diag['time'][0,e] for e in relevant if i in (diag['ii'][e],diag['jj'][e])],default=self.r9_horizon) for i in group}
                    ranks=[sorted(group,key=lambda i:(arrival[i],ids[i])),sorted(group,key=lambda i:(-arrival[i],ids[i]))]
                    if self.r9_variant=='R9-C':ranks+=[sorted(group,key=lambda i:(-priority[i],arrival[i],ids[i]))]
                    for rank in ranks:
                        s=copy.deepcopy(carried);oo=[]
                        for pos,i in enumerate(rank):s[i]=profile(HIGH if pos==0 else max(90,130-20*(pos-1)),release,CRUISE,'group_rank_'+str(pos))
                        for e in relevant:
                            a,b=int(diag['ii'][e]),int(diag['jj'][e])
                            if a in rank and b in rank:
                                lead,follow=(a,b) if rank.index(a)<rank.index(b) else (b,a)
                                oo.append(dict(lead=ids[lead],follow=ids[follow],region=diag['region'][0,e].tolist(),release=release,group=True))
                        schedules.append(s);labels.append('group:'+'>'.join(ids[i] for i in rank));orders.append(oo)
                # Detect inconsistent pairwise time preferences explicitly. Group
                # proposals use total rankings, so their committed orders are acyclic.
                cycle_edges=[(int(diag['ii'][e]),int(diag['jj'][e])) if diag['passage_i'][0,e]<=diag['passage_j'][0,e] else (int(diag['jj'][e]),int(diag['ii'][e])) for e in relevant]
                self._cycle_detected=cyclic(cycle_edges)
        if len(schedules)>MAX_CANDIDATES:
            # Preserve baseline/persistence and a balanced tail of coordinated options.
            keep=list(range(min(42,len(schedules))))+list(range(max(42,len(schedules)-(MAX_CANDIDATES-42)),len(schedules)))
            schedules=[schedules[i] for i in keep];labels=[labels[i] for i in keep];orders=[orders[i] for i in keep];truncated=True
        if time.perf_counter()-started>1.65:
            return self.finish(state,baseline,detail,original_detail,started,[],{},'R7_runtime_guard',True,[],1,commit)
        # Interleave individual/joint designs before bounded batches, preventing
        # runtime truncation from systematically hiding the joint alternatives.
        fixed=[i for i,label in enumerate(labels) if label in ['R7','persistent']]
        individual=[i for i,label in enumerate(labels) if label.startswith('individual:')]
        joint=[i for i,label in enumerate(labels) if label.startswith(('pair:','group:'))]
        order=fixed.copy()
        for z in range(max(len(individual),len(joint))):
            if z<len(individual):order.append(individual[z])
            if z<len(joint):order.append(joint[z])
        schedules=[schedules[i] for i in order];labels=[labels[i] for i in order];orders=[orders[i] for i in order]
        chunks=[];used=0
        for lo in range(0,len(schedules),16):
            if lo and time.perf_counter()-started>1.8:truncated=True;break
            chunks.append(self.evaluate_long(state,pars,baseline,schedules[lo:lo+16]));used+=min(16,len(schedules)-lo)
        schedules=schedules[:used];labels=labels[:used];orders=orders[:used]
        p,dt,u=[np.concatenate([x[i] for x in chunks],axis=0) for i in range(3)]
        m={k:np.concatenate([x[3][k] for x in chunks]) for k in chunks[0][3]}
        allpairs={k:(chunks[0][4][k] if k in ['ii','jj'] else np.concatenate([x[4][k] for x in chunks])) for k in chunks[0][4]}
        # Never exchange a short-horizon safe R7 action for a short-horizon unsafe one.
        order_ok=order_feasibility(p,dt,orders,state,self.single)
        eligible=order_ok.copy()
        if original_detail['audit']['selected_predicted_restricted_s']<1e-7 and original_detail['audit']['selected_predicted_collision_s']<1e-7 and original_detail['audit']['selected_predicted_outside_s']<1e-7:
            eligible &= m['short_safe'];eligible[0]=True
        keys=[(int(not eligible[i]),*self.key(m,i)) for i in range(len(schedules))]
        best=min(range(len(schedules)),key=lambda i:keys[i])
        if self.r9_variant=='R9-C' and m['both_ok'][best] and eligible[best]:
            ceiling=m['objective'][best]+min(5.,.01*abs(m['objective'][best]))
            near=[i for i in range(len(schedules)) if eligible[i] and m['both_ok'][i] and m['objective'][i]<=ceiling]
            penalties=np.zeros(len(schedules));normalizer=0.
            if not self.single:
                for e in relevant:
                    i,j=int(diag['ii'][e]),int(diag['jj'][e]);weight=abs(float(np.log(priority[i]/priority[j])));normalizer+=weight
                    region=diag['region'][0,e];ti=np.linalg.norm(p[:,i]-region,axis=-1).argmin(1);tj=np.linalg.norm(p[:,j]-region,axis=-1).argmin(1)
                    inverted=(ti>tj) if priority[i]>priority[j] else (tj>ti)
                    penalties+=weight*inverted
            if normalizer>1e-8:best=min(near,key=lambda i:(m['objective'][i]+5*penalties[i]/normalizer,i))
        persistent=labels.index('persistent') if 'persistent' in labels else None
        if persistent is not None and eligible[persistent] and m['both_ok'][persistent] and m['both_ok'][best]:
            if now<self.commit_until or m['objective'][persistent]<=m['objective'][best]+3:best=persistent
        selected=plans_from_arrays(p[best],dt[best],u[best],ids)
        for a in ids:selected[a]['captured']=bool(selected[a]['durations'].sum()<self.r9_horizon-1e-7)
        if best==0:selected=baseline
        if commit:
            newcommit={ids[i]:copy.deepcopy(pr) for i,pr in schedules[best].items()}
            if labels[best]!='persistent':self.commit_until=now+30
            self.commitments=newcommit;self.order_commitments=copy.deepcopy(orders[best])
        pairs=[]
        for e in relevant:
            i,j=int(diag['ii'][e]),int(diag['jj'][e]);key='|'.join(sorted([state['ids'][i],state['ids'][j]]))
            if key not in self.event_last or now-self.event_last[key]>60:self.event_first[key]=now
            self.event_last[key]=now
            requested=next((o for o in orders[best] if set([o['lead'],o['follow']])==set([state['ids'][i],state['ids'][j]])),None)
            region=np.array(requested['region']) if requested else diag['region'][0,e];ai=p[best,i] if i<n else state['p'][i]+np.arange(p.shape[2])[:,None]*10*state['velocity'][i]
            aj=p[best,j] if j<n else state['p'][j]+np.arange(p.shape[2])[:,None]*10*state['velocity'][j]
            ti=float(passage(ai,dt[best,i] if i<n else np.full(dt.shape[2],10.),region)[0]);tj=float(passage(aj,dt[best,j] if j<n else np.full(dt.shape[2],10.),region)[0])
            pairs.append(dict(i=state['ids'][i],j=state['ids'][j],first_predicted_time=self.event_first[key],region=region.tolist(),baseline_cpa_m=float(diag['minimum'][0,e]),baseline_tcpa_s=float(diag['time'][0,e]),selected_cpa_m=float(allpairs['minimum'][best,e]),predicted_passage_i=now+ti,predicted_passage_j=now+tj,selected_order=state['ids'][i] if ti<tj else state['ids'][j],priority_i=float(priority[i]) if i<n else None,priority_j=float(priority[j]) if j<n else None))
        candidate_rows=[dict(label=labels[i],selected=i==best,eligible=bool(eligible[i]),order_feasible=bool(order_ok[i]),safe=bool(m['both_ok'][i]),minimum_separation_m=float(m['min_separation'][i]),terminal_minimum_m=float(m['terminal_conflict_minimum_m'][i]),objective=float(m['objective'][i]),schedules={ids[k]:v for k,v in schedules[i].items()}) for i in range(len(schedules))]
        detail['audit'].update(generated_candidates=len(schedules),restricted_safe_candidates=int(m['static_ok'].sum()),separation_safe_candidates=int(m['separation_ok'].sum()),both_safe_candidates=int((m['both_ok']&eligible).sum()),minimum_candidate_separation_m=float(m['min_separation'].min()),maximum_candidate_separation_m=float(m['min_separation'].max()),selected_predicted_separation_m=float(m['min_separation'][best]),selected_predicted_restricted_s=float(m['restricted_s'][best]),selected_predicted_collision_s=float(m['collision_s'][best]),selected_predicted_outside_s=float(m['outside_s'][best]),emergency=bool(not m['both_ok'][best]),safer_candidate_rejected=False,horizon_s=self.r9_horizon,cpa_horizon_s=self.r9_horizon,runtime_expansion_skipped=bool(truncated or time.perf_counter()-started>GUARD),terminal_conflict_minimum_m=float(m['terminal_conflict_minimum_m'][best]),cost_components={k:float(m[k][best]) for k in ['terminal_s','flight_s','static_adaptive','dynamic_adaptive','boundary','static_mandatory','dynamic_mandatory','terminal_turning_reserve','terminal_future_risk','objective']})
        if int(now)%30==0:self.long_predictions.append(dict(time=now,ids=ids,path=p[best],duration=dt[best],commands=u[best],label=labels[best],pairs=pairs))
        return self.finish(state,selected,detail,original_detail,started,candidate_rows,schedules[best],labels[best],truncated,pairs,len(schedules),commit)

    def finish(self,state,chosen,detail,original,started,candidates,schedule,label,truncated,pairs,count,commit):
        ids=list(chosen);post=np.array([chosen[a]['commands'][0] for a in ids]);pars=np.array(detail['parameters']);changed=np.any(abs(post-detail['proposed_commands'])>1e-7,axis=1)
        if commit:self.previous=dict(zip(ids,pars.copy()));self.last=dict(zip(ids,post.copy()));self.fallback.previous_commands=copy.deepcopy(self.last)
        detail.update(executed_commands=post,override=bool(changed.any()),override_aircraft_fraction=float(changed.mean()),decision_s=time.perf_counter()-started,predicted_first_positions={a:chosen[a]['path'][1].copy() for a in ids})
        override=False
        for i,a in enumerate(ids):
            old=self._intended_before.get(a)
            if old:
                intended=target_action(state['v'][i],old['target'] if state['time']<old['release'] else old['after'])
                override |= abs(post[i,1]-intended)>.05
        self.r9_totals['candidates']+=count;self.r9_totals['adoptions']+=not label.startswith('R7');self.r9_totals['schedule_overrides']+=override;self.r9_totals['truncated']+=bool(truncated or detail['decision_s']>GUARD)
        self.coordination_rows.append(dict(time=state['time'],variant=self.r9_variant,horizon=self.r9_horizon,label=label,baseline_seconds=original['decision_s'],total_seconds=detail['decision_s'],generated=count,truncated=truncated or detail['decision_s']>GUARD,baseline_guard=original['audit'].get('runtime_expansion_skipped',False),schedule_override=bool(override),cycle_detected=self._cycle_detected,cycle_handling='Acyclic total rankings for group candidates',commit_until=self.commit_until,pairs=pairs,candidates=candidates,order_commitments=copy.deepcopy(self.order_commitments)))
        for i,a in enumerate(ids):
            pr=schedule.get(i);intended=target_action(state['v'][i],pr['target'] if state['time']<pr['release'] else pr['after']) if pr else None
            old=self._intended_before.get(a);previous=target_action(state['v'][i],old['target'] if state['time']<old['release'] else old['after']) if old else None
            self.schedule_rows.append(dict(time=state['time'],agent=a,label=label,intended_target_tas=pr['target'] if pr else None,release=pr['release'] if pr else None,intended_speed_action=float(intended) if intended is not None else None,previous_intended_speed_action=float(previous) if previous is not None else None,executed_speed_action=float(post[i,1]),baseline_speed_action=float(original['executed_commands'][i,1]),executed_heading_action=float(post[i,0]),baseline_heading_action=float(original['executed_commands'][i,0]),priority=float(pars[i,1]) if not self.single else None,schedule_active=pr is not None,schedule_overridden=bool(previous is not None and abs(post[i,1]-previous)>.05)))
        assert np.allclose(post[:,0],original['executed_commands'][:,0]),'A/B/C must retain R7 immediate heading commands'
        self.horizon=self.options['horizon'] if label.startswith('R7') else self.r9_horizon
        self.record(chosen,state,detail)
        return chosen,detail

class R9SA(R9Mixin,HorizonSA):pass
class R9MA(R9Mixin,HorizonMA):pass
