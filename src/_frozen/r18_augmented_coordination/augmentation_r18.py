"""Additive full-joint search; priorities never enter the field or objective."""
import r18_boot
import copy,time
import numpy as np,shapely
from controller_r18 import R18Mixin,R18SA,R18MA
from geometry_r15 import LAT_ACCEL,LONG_ACCEL
from geometry import signed
from controller_r10 import COSTS

EXTRA_CAP=64
SEARCH_STOP=1.65
FINE_STOP=1.78

def components(links):
    unseen=set(range(len(links)));groups=[]
    while unseen:
        part={min(unseen)};stack=list(part)
        while stack:
            for j in np.flatnonzero(links[stack.pop()]):
                if int(j) not in part:part.add(int(j));stack.append(int(j))
        unseen-=part
        if len(part)>1:groups.append(sorted(part))
    return groups

class AugmentationMixin:
    persistence_seconds=30
    def conflict_groups(self,state,bp,bd,inc):
        p=state['p'];v=state['velocity'];ids=state['ids'];n=len(ids);r=p[:,None]-p[None];dv=v[:,None]-v[None];distance=np.linalg.norm(r,axis=-1);closing=np.sum(r*dv,axis=-1);tc=np.clip(-closing/np.maximum(np.sum(dv*dv,axis=-1),1e-9),0,120);cpa=np.linalg.norm(r+tc[...,None]*dv,axis=-1);raw=(cpa<14000)&(distance<80000)&(tc>0);np.fill_diagonal(raw,False)
        path=bp[inc,np.arange(n)];duration=bd[inc,np.arange(n)];rel=path[:,None,:-1]-path[None,:,:-1];vel=np.diff(path,axis=1)/np.maximum(duration[...,None],1e-9);rv=vel[:,None]-vel[None];elapsed=np.minimum(duration[:,None],duration[None]);tau=np.clip(-np.sum(rel*rv,-1)/np.maximum(np.sum(rv*rv,-1),1e-9),0,elapsed);sep=np.linalg.norm(rel+tau[...,None]*rv,axis=-1);live=elapsed>0;future=np.where(live,sep,np.inf).min(-1);pred=(future<14000)&(distance<80000);np.fill_diagonal(pred,False)
        if not hasattr(self,'_conflict_memory'):self._conflict_memory={};self._previous_edges=set();self._group_memory={}
        now=state['time'];links=raw.copy();memory_only=np.zeros_like(raw);genuine=np.zeros_like(raw)
        if self.r18_variant=='R18-D':
            links |= pred
            for i in range(n):
                for j in range(i+1,n):
                    key=tuple(sorted([ids[i],ids[j]]));evidence=bool(links[i,j]);old=self._conflict_memory.get(key)
                    resolved=bool(distance[i,j]>16000 and closing[i,j]>0 and future[i,j]>16000);genuine[i,j]=genuine[j,i]=resolved
                    if evidence:self._conflict_memory[key]=now
                    elif old is not None and now-old<=self.persistence_seconds and not resolved:links[i,j]=links[j,i]=True;memory_only[i,j]=memory_only[j,i]=True
                    elif old is not None and (resolved or now-old>self.persistence_seconds):self._conflict_memory.pop(key,None)
        groups=components(links);weights=np.ones(n);scores=np.ones(n);orders=[];reversals=0
        if groups:
            radius=state['v']**2/LAT_ACCEL;clear=np.maximum(0,signed(p,self.geo.obstacle));angles=np.radians(state['h'][:,None]+np.arange(8)[None]*45);probes=p[:,None]+np.maximum(radius,1500)[:,None,None]*np.stack([np.cos(angles),np.sin(angles)],-1);segments=shapely.linestrings(np.stack([np.broadcast_to(p[:,None],probes.shape),probes],-2));room=shapely.covers(self.geo.sector.difference(self.geo.obstacle.buffer(500)),segments).mean(1);eta=np.where(links,tc,np.inf).min(1);scores=1+(1-room)+.75*radius/(radius+clear+1)+.25*np.exp(-eta/60)
            for group in groups:
                key=tuple(sorted(ids[i] for i in group));order=sorted(group,key=lambda i:(-scores[i],float(p[i,0]),float(p[i,1])));old=self._group_memory.get(key)
                if old and now-old['last_seen']>30:old=None
                if old:
                    previous=[ids.index(a) for a in old['order']]
                    if now<old['hold_until'] or scores[order[0]]<1.2*scores[previous[0]]:order=previous
                    elif [ids[i] for i in order]!=old['order']:reversals+=1
                rawweights=np.sort(np.exp(np.log(2)*(scores[group]-np.mean(scores[group]))))[::-1]
                for rank,i in enumerate(order):weights[i]=rawweights[rank]
                names=[ids[i] for i in order];hold=old['hold_until'] if old and names==old['order'] else now+60;self._group_memory[key]=dict(order=names,hold_until=hold,last_seen=now);orders.append(order)
        edges={tuple(sorted([ids[i],ids[j]])) for i,j in zip(*np.where(np.triu(links,1)))};deactivated=self._previous_edges-edges;activated=edges-self._previous_edges;self._previous_edges=edges
        meta=dict(groups=[[ids[i] for i in g] for g in groups],priorities=weights,constraint_scores=scores,orders=[[ids[i] for i in g] for g in orders],priority_reversals=reversals,raw_edges=[list(x) for x in zip(*np.where(np.triu(raw,1)))],predicted_edges=[list(x) for x in zip(*np.where(np.triu(pred,1)))],memory_edges=[list(x) for x in zip(*np.where(np.triu(memory_only,1)))],active_edges=[list(x) for x in sorted(edges)],deactivated_edges=[list(x) for x in sorted(deactivated)],activated_edges=[list(x) for x in sorted(activated)],persistence_seconds=self.persistence_seconds if self.r18_variant=='R18-D' else 0)
        return groups,orders,weights,meta

    def independent_cost(self,bp,bd,state):
        start,end=bp[:,:,:-1],bp[:,:,1:];lines=shapely.linestrings(np.stack([start,end],-2));active=bd>0;clear=shapely.distance(lines,self.geo.obstacle);safe=np.all((clear>=500+(LAT_ACCEL+LONG_ACCEL)*bd**2/8-1e-7)|~active,axis=-1)&np.all(shapely.covers(self.geo.sector,lines)|~active,axis=-1)
        terminal=np.column_stack([self.nav.query(a,bp[:,i,-1])[0] for i,a in enumerate(state['ids'])]);terminal=np.where(bd.sum(-1)<self.r10_horizon-1e-7,0,terminal)/150;safe &= np.isfinite(terminal)
        return safe,bd.sum(-1)+terminal

    @staticmethod
    def fine_rank(m,index,fine):
        coarse=bool(m.get('coarse_ok',m['both_ok'])[index]);qualified=coarse and fine['safe']
        if qualified:return (0,0.,0.,float(m['objective'][index]))
        return (1,int(not fine['safe']),float(fine['obstacle_contact_seconds']+max(0,9260-fine['minimum_separation_m'])/1000),float(m['collision_s'][index]+m['restricted_s'][index]+m['outside_s'][index]+m['penetration_s'][index]+m['severity_s'][index]),float(m.get('geometric_contact_s',m['restricted_s'])[index]+m.get('geometric_deficit',m['restricted_s'])[index]/1000.+m['buffer_s'][index]),float(m['flight_s'][index]+m['terminal_s'][index]+m['terminal_turning_reserve'][index]+m['terminal_future_risk'][index]))

    def augment_choice(self,bp,bd,bu,specs,state,pars,m,choice,bestindex,started,order):
        m,choice,bestindex,inc=R18Mixin.augment_choice(self,bp,bd,bu,specs,state,pars,m,choice,bestindex,started,order);row=self._augmentation;begun=time.perf_counter();n=len(inc);self._assigned_priorities=np.ones(n);row['conflict_checked']=False;incfine=self._selected_fine;inc_rank=self.fine_rank(m,bestindex,incfine);row['incumbent_rank']=inc_rank;row['selected_rank']=inc_rank;row['original_components']={k:float(m[k][bestindex]) for k in COSTS};row['best_original_ranked_index']=int(min(range(len(choice)),key=lambda i:self.key(dict(m,both_ok=m['coarse_ok']),i)))
        if self.single or time.perf_counter()-started>=SEARCH_STOP-.03:
            row['additional_skipped']=True;row['skip_reason']='single_aircraft' if self.single else 'insufficient_time';return m,choice,bestindex,inc
        groups=orders=[];weights=np.ones(n);meta={};source='ordinary' if self.r18_variant=='R18-B' else 'priority'
        if source=='priority':groups,orders,weights,meta=self.conflict_groups(state,bp,bd,inc);row.update(meta);row['conflict_checked']=True
        row['generation_seconds']=time.perf_counter()-begun;self._assigned_priorities=weights.copy();extra=[];chunks=[];labels=[];seen={tuple(x) for x in choice};attempts=[];truncated=False;metric_seconds=0.;bestcoarsekey=self.key(dict(m,both_ok=m['coarse_ok']),bestindex);base=inc.copy()
        def evaluate(designs,label):
            nonlocal metric_seconds,truncated
            remaining=EXTRA_CAP-len(extra);unique=[]
            for x in designs:
                key=tuple(int(k) for k in x)
                if key not in seen and len(unique)<remaining:seen.add(key);unique.append(np.array(x,int))
            if not unique:return None
            if time.perf_counter()-started>=SEARCH_STOP:truncated=True;return None
            x=np.array(unique);t0=time.perf_counter();mm,_=self.evaluate_joint_arrays(bp[x,np.arange(n)[None]],bd[x,np.arange(n)[None]],bu[x,np.arange(n)[None]],state,pars);metric_seconds+=time.perf_counter()-t0;offset=len(extra);extra.extend(x);chunks.append(mm);labels.extend([dict(label) for _ in x]);j=min(range(len(x)),key=lambda j:self.key(mm,j));return self.key(mm,j),x[j].copy(),offset+j
        if source=='ordinary':
            # A second coordinate sweep starts at actors least recently visited.
            for actor in list(reversed(order))+list(order):
                if len(extra)>=EXTRA_CAP or time.perf_counter()-started>=SEARCH_STOP:break
                designs=np.repeat(base[None],len(bp),axis=0);designs[:,actor]=np.arange(len(bp));result=evaluate(designs,dict(actor=state['ids'][actor],attempt=0,order='ordinary_reverse_sweep'))
                if result and result[0]<bestcoarsekey:bestcoarsekey,base,_=result
        elif groups:
            gen=time.perf_counter();static,travel=self.independent_cost(bp,bd,state);row['generation_seconds']+=time.perf_counter()-gen;active=sum(len(g) for g in groups);per_actor=min(len(bp),max(3,(EXTRA_CAP-2*len(groups))//max(1,2*(active-len(groups)))))
            for attempt in range(2):
                if len(extra)>=EXTRA_CAP or time.perf_counter()-started>=SEARCH_STOP:break
                passorders=[list(g) for g in orders]
                if attempt:
                    g=max(passorders,key=len);g[0],g[1]=g[1],g[0]
                design=inc.copy();actors=[]
                for group in passorders:
                    leader=group[0];ranked=sorted(range(len(bp)),key=lambda k:(not static[k,leader],travel[k,leader],k));design[leader]=ranked[0];evaluate([design.copy()],dict(actor=state['ids'][leader],attempt=attempt,leader=True,order=[state['ids'][i] for i in group]));fixed=[leader]
                    for actor in group[1:]:
                        if len(extra)>=EXTRA_CAP or time.perf_counter()-started>=SEARCH_STOP:break
                        ranked=sorted(range(len(bp)),key=lambda k:(not static[k,actor],travel[k,actor],k));short=[]
                        for k in [ranked[0],int(inc[actor]),3,8,10,11,16,17]+ranked:
                            if k not in short:short.append(k)
                            if len(short)>=per_actor:break
                        designs=np.repeat(design[None],len(short),axis=0);designs[:,actor]=short;result=evaluate(designs,dict(actor=state['ids'][actor],attempt=attempt,leader=False,conditioned_on=[state['ids'][i] for i in fixed],order=[state['ids'][i] for i in group]))
                        if result:design=result[1]
                        actors.append(dict(agent=state['ids'][actor],priority=float(weights[actor]),conditioned_on=[state['ids'][i] for i in fixed],selected_candidate=int(design[actor])));fixed.append(actor)
                attempts.append(dict(attempt=attempt,reversed_top_pair=bool(attempt),orders=[[state['ids'][i] for i in g] for g in passorders],design=design.copy(),actors=actors))
        row['attempts']=attempts;row['additional_ordinary_evaluations']=len(extra) if source=='ordinary' else 0;row['priority_evaluations']=len(extra) if source=='priority' else 0;row['metric_seconds']=metric_seconds;row['additional_skipped']=not bool(extra);row['skip_reason']=('no_conflict' if source=='priority' and not groups else 'no_unique_candidates') if not extra else '';row['additional_truncated']=bool(truncated or time.perf_counter()-started>=SEARCH_STOP and len(extra)<EXTRA_CAP);row['additional_cap_hit']=len(extra)>=EXTRA_CAP
        if not extra:row['additional_seconds']=time.perf_counter()-begun;return m,choice,bestindex,inc
        em={k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]};em['coarse_ok']=em['both_ok'].copy();em['fine_checked']=np.zeros(len(extra),bool);qualified=np.zeros(len(extra),bool);row['additional_coarse_feasible']=int(em['coarse_ok'].sum());row['best_additional_objective']=float(em['objective'].min());row['best_additional_ranked_objective']=float(em['objective'][min(range(len(extra)),key=lambda i:self.key(em,i))]);selection=None;best_rank=inc_rank;selectedfine=incfine;fine_count=0
        for j in sorted(range(len(extra)),key=lambda i:self.key(em,i)):
            if fine_count>=3 or time.perf_counter()-started>=FINE_STOP:break
            if inc_rank[0]==0 and (not em['coarse_ok'][j] or em['objective'][j]>=inc_rank[-1]-1e-9):continue
            f=self.fine_check(state,bu[extra[j],np.arange(n)]);fine_count+=1;em['fine_checked'][j]=True;qualified[j]=bool(em['coarse_ok'][j] and f['safe']);rank=self.fine_rank(em,j,f)
            if rank<best_rank:selection=j;best_rank=rank;selectedfine=f
        em['both_ok']=qualified
        offset=len(choice);combined={k:np.concatenate([m[k],em[k]]) for k in m};choice=np.concatenate([choice,np.asarray(extra)]);selectedindex=bestindex if selection is None else offset+selection;selectedchoice=choice[selectedindex];self._selected_fine=selectedfine;self._refine_meta['fine_validated_candidates']+=fine_count
        self._refine_meta['fine_safe_candidates']+=int(qualified.sum());row['additional_fine_feasible']=int(qualified.sum())
        self._refine_meta['coarse_safe_candidates']+=int(em['coarse_ok'].sum());self._fine_evaluations+=fine_count
        row.update(selected_source=source if selection is not None else 'original',selected_index=int(selectedindex),selected_choice=selectedchoice.copy(),selected_objective=float(combined['objective'][selectedindex]),objective_improvement=float(row['incumbent_objective']-combined['objective'][selectedindex]),ranking_improved=selection is not None,invariant_violation=bool(best_rank>inc_rank),selected_safe=bool(combined['both_ok'][selectedindex]),selected_rank=best_rank,additional_fine_validations=fine_count,additional_seconds=time.perf_counter()-begun,selected_alternative_order=bool(selection is not None and labels[selection].get('attempt')==1),selected_components={k:float(combined[k][selectedindex]) for k in COSTS},additional_designs=[dict(index=offset+j,choice=x,objective=float(em['objective'][j]),coarse_safe=bool(em['coarse_ok'][j]),fine_checked=bool(em['fine_checked'][j]),selected=j==selection,**labels[j]) for j,x in enumerate(extra)])
        if selection is not None:row['selected_path']=bp[selectedchoice,np.arange(n)].copy()
        self.coordination_rows.append(dict(time=state['time'],ids=state['ids'],priorities=weights,groups=meta.get('groups',[]),constraint_scores=meta.get('constraint_scores',weights),priority_reversals=meta.get('priority_reversals',0),attempts=attempts,selected_coordinated=source=='priority' and selection is not None,selected_choice=selectedchoice,conditional_evaluations=0,coordination_truncated=row['additional_truncated'],fallback_no_feasible_combination=not bool(em['coarse_ok'].any()),selected_jointly_safe=row['selected_safe']))
        assert not row['invariant_violation']
        return combined,choice,selectedindex,selectedchoice

class R18AugSA(AugmentationMixin,R18SA):pass
class R18AugMA(AugmentationMixin,R18MA):pass
