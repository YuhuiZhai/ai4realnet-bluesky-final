"""Unchanged R18-B search, exported safe alternatives, and two-phase selection."""
import r19_boot
from r19_boot import *
import copy,time,types
import numpy as np,shapely
import controller_r18 as base
from augmentation_r18 import R18AugMA
from geometry import signed
import prediction_r18 as prediction

GLOBAL_SIZE=283;AIR_FEATURES=24;CANDIDATE_SIZE=21+MAX_AIRCRAFT*AIR_FEATURES
POOL_STOP=1.78;MAX_EXPORT_FINE=8
line='m,choice,bestindex,bestchoice=self.augment_choice(bp,bd,bu,specs,state,pars,m,choice,bestindex,started,order)'
assert base.source.count(line)==1
replacement=line+'''
    pool=self.export_pool(bp,bd,bu,specs,state,pars,m,choice,bestindex,started)
    self._prepared_seconds=time.perf_counter()-started
    requested,inference_seconds=yield pool
    started=time.perf_counter()-self._prepared_seconds-inference_seconds
    bestindex,bestchoice=self.select_pool(pool,requested,m,choice,bestindex)
'''
source=base.source.replace('def execute(', 'def search_generator(',1).replace(line,replacement)
namespace=dict(base.namespace);exec(compile(source,'r19_preserved_search','exec'),namespace)

class R19MA(R18AugMA):
    search_generator=namespace['search_generator']
    def initialize_r19(self,e):
        self.initialize_r18('R18-B',e);self.r19_rows=[];self.r19_observations=[];self._pending=None;self._cached_result=None;self._fine_cache={};self._policy_info={};self._requested=0;self._inference_seconds=0.

    def fine_check(self,state,u):
        result=super().fine_check(state,u)
        if hasattr(self,'_fine_cache'):self._fine_cache[np.asarray(u,dtype=np.float32).tobytes()]=result
        return result

    def global_features(self,state):
        n=len(state['ids']);extra=np.zeros((MAX_AIRCRAFT,10));p=state['p'];dist=np.linalg.norm(p[:,None]-p[None],axis=-1);np.fill_diagonal(dist,np.inf)
        for i,a in enumerate(state['ids']):
            rem=float(self.nav.query(a,p[i:i+1])[0][0]);previous=self.last.get(a,np.zeros(2));spec=self.commitments.get(a,{})
            extra[i]=[state['v'][i]/170,np.cos(np.radians(state['h'][i])),np.sin(np.radians(state['h'][i])),min(400000,rem)/200000,*previous,max(0,max(spec.get('heading_release',0),spec.get('speed_release',0))-state['time'])/120,min(100000,float(dist[i].min()))/20000,float((dist[i]<20000).sum())/10,1]
        out=np.r_[self._native_observation,extra.ravel()];assert len(out)==GLOBAL_SIZE
        return np.nan_to_num(np.clip(out,-10,10),nan=0,posinf=10,neginf=-10).astype(np.float32)

    def empty_pool(self,state):
        return dict(obs=dict(global_state=self.global_features(state),candidates=np.zeros((K,CANDIDATE_SIZE),np.float32),mask=np.zeros(K,bool),prior=np.zeros(K,np.float32)),entries=[],incumbent_index=-1,coarse_unique=0,extra_fine=0,export_seconds=0.,generation_seconds=self._prepared_seconds,incumbent_feasible=False)

    def prepare(self,state,native_observation):
        assert self._pending is None and self._cached_result is None
        self._native_observation=np.asarray(native_observation,dtype=np.float32);self.nav.reset();self.viability_cache={};self._augmentation={};self._selected_fine=None;self._refine_meta={};self._fine_evaluations=0;self._fine_cache={};self._policy_info={}
        begun=time.perf_counter();self._pending=self.search_generator(state,np.zeros(48),commit=True)
        try:pool=next(self._pending)
        except StopIteration as stop:
            self._cached_result=stop.value;self._pending=None;self._prepared_seconds=time.perf_counter()-begun;pool=self.empty_pool(state)
        pool['generation_seconds']=self._prepared_seconds;self._pool=pool;self._prepared_time=float(state['time']);return pool['obs']

    def export_pool(self,bp,bd,bu,specs,state,pars,m,choice,incumbent,started):
        begun=time.perf_counter();n=len(state['ids']);idx=np.arange(n);coarse=m['coarse_ok'];incsafe=bool(m['both_ok'][incumbent]);incfine=self._selected_fine
        # Deduplicate realized native first intervals, including CAS clipping,
        # turn saturation, float32 transport, and native arrival capture.
        controls=bu[choice,idx[None],0];p,h,v,dt,first=prediction.interval(np.broadcast_to(state['p'],(len(choice),n,2)),np.broadcast_to(state['h'],(len(choice),n)),np.broadcast_to(state['v'],(len(choice),n)),controls,np.array([self.goals[a] for a in state['ids']])[None])
        signature=np.concatenate([np.round((p-state['p'][None]).reshape(len(choice),-1)/.5),np.round(first['heading'][...,5]/.05),np.round(h/.05),np.round(first['speed'][...,5]/.05),np.round(v/.05)],axis=1)
        energy=m['objective'];ordered=sorted(np.flatnonzero(coarse & np.isfinite(energy)),key=lambda j:(float(energy[j]),int(j)));seen=set();unique=[]
        if incsafe:seen.add(signature[incumbent].tobytes());unique.append(int(incumbent))
        for j in ordered:
            key=signature[j].tobytes()
            if key not in seen:seen.add(key);unique.append(int(j))
        # A competitive pool is diversified by executable speed/heading changes.
        shortlist=unique[:64];chosen=[];fine_map={};extra_fine=0;new_fine_safe=0
        if incsafe:chosen=[int(incumbent)];fine_map[int(incumbent)]=incfine
        scale=max(10.,float(np.median(np.abs(energy[shortlist]-energy[incumbent])))) if shortlist and np.isfinite(energy[incumbent]) else 100.
        remaining=[j for j in shortlist if j not in chosen];features=np.concatenate([controls[...,0],controls[...,1],(v-state['v'][None])/5],axis=1)
        while remaining and len(chosen)<K:
            if time.perf_counter()-started>=POOL_STOP:break
            reference=chosen or [incumbent]
            def priority(j):
                gap=(energy[j]-np.nanmin(energy[shortlist]))/scale
                diversity=min(float(np.linalg.norm(features[j]-features[k])/np.sqrt(3*n)) for k in reference)
                return (np.clip(gap,0,20)-.5*diversity,j)
            j=min(remaining,key=priority);remaining.remove(j);u=bu[choice[j],idx];key=np.asarray(u,dtype=np.float32).tobytes();fine=self._fine_cache.get(key)
            if fine is None:
                if extra_fine>=MAX_EXPORT_FINE:break
                fine=self.fine_check(state,u);extra_fine+=1;new_fine_safe+=int(coarse[j] and fine['safe'])
            m['fine_checked'][j]=True;m['both_ok'][j]=bool(coarse[j] and fine['safe'])
            if m['both_ok'][j]:chosen.append(j);fine_map[j]=fine
        self._refine_meta['fine_validated_candidates']+=extra_fine;self._refine_meta['fine_safe_candidates']+=new_fine_safe;self._fine_evaluations+=extra_fine
        obs=dict(global_state=self.global_features(state),candidates=np.zeros((K,CANDIDATE_SIZE),np.float32),mask=np.zeros(K,bool),prior=np.zeros(K,np.float32));entries=[]
        current_remaining=np.array([float(self.nav.query(a,state['p'][i:i+1])[0][0]) for i,a in enumerate(state['ids'])]);current_remaining=np.nan_to_num(current_remaining,posinf=400000)
        objective_reference=float(energy[incumbent]) if np.isfinite(energy[incumbent]) else min([float(energy[j]) for j in chosen],default=0.)
        coarse_rank={j:k/max(1,len(ordered)-1) for k,j in enumerate(ordered)};original_count=self._augmentation['original_evaluations']
        for slot,j in enumerate(chosen):
            fine=fine_map[j];roll=fine['fine'];path=roll['path'];commands=roll['commands'];lines=shapely.linestrings(np.stack([path[:,:-1],path[:,1:]],axis=-2));live=roll['dt']>0
            clear=np.where(live,shapely.distance(lines,self.geo.obstacle),np.inf).min(1);sector=np.where(live,shapely.distance(lines,self.geo.sector.boundary),np.inf).min(1);distance=np.linalg.norm(np.diff(path,axis=1),axis=-1).sum(1)
            terminal=np.array([float(self.nav.query(a,path[i,-1:])[0][0]) for i,a in enumerate(state['ids'])]);arrived=roll['dt'].sum(1)<self.r10_horizon-1e-7;terminal=np.where(arrived,0,np.nan_to_num(terminal,posinf=400000));progress=current_remaining-terminal
            delta=commands[:,0];turn=int((abs(delta[:,0])>.1).sum());speed=int((abs(delta[:,1])>.1).sum());isinc=j==incumbent;source='original' if j<original_count else 'reverse_coordinate';gap=(float(energy[j])-objective_reference)/scale
            summary=[energy[j]/20000,gap,m['terminal_s'][j]/20000,m['flight_s'][j]/1200,m['static_adaptive'][j]/1000,m['dynamic_adaptive'][j]/1000,m['boundary'][j]/1000,m['static_mandatory'][j]/1000,m['dynamic_mandatory'][j]/1000,fine['minimum_separation_m']/20000,float(clear.min())/10000,float(sector.min())/20000,distance.sum()/200000,progress.sum()/200000,m['terminal_turning_reserve'][j]/2000,m['terminal_future_risk'][j]/2000,turn/n,speed/n,float(isinc),float(j>=original_count),coarse_rank.get(j,0.)]
            aircraft=np.zeros((MAX_AIRCRAFT,AIR_FEATURES))
            for i,a in enumerate(state['ids']):
                family=specs[choice[j,i]][i]['family'];onehot=[float(family==x) for x in ['temporal','spatial','hybrid']];hh=roll['heading'][i,-1]
                row=[*(path[i,-1]/100000),*((self.goals[a]-path[i,-1])/100000),np.cos(np.radians(hh)),np.sin(np.radians(hh)),roll['speed'][i,-1]/170,*delta[i],(roll['speed'][i,10]-state['v'][i])/10,((roll['heading'][i,10]-state['h'][i]+180)%360-180)/45,distance[i]/20000,progress[i]/20000,terminal[i]/200000,clear[i]/10000,sector[i]/20000,1.,float(not arrived[i]),*onehot]
                aircraft[i,:len(row)]=row
            obs['candidates'][slot]=np.nan_to_num(np.clip(np.r_[summary,aircraft.ravel()],-10,10),nan=0,posinf=10,neginf=-10);obs['mask'][slot]=True
            # Commitment-aware prior: never demote the selected incumbent merely
            # because an uncommitted original candidate has lower raw energy.
            obs['prior'][slot]=.05 if isinc else -float(np.clip(max(0,gap),0,3))
            entries.append(dict(index=int(j),incumbent=isinc,source=source,objective=float(energy[j]),objective_gap=float(energy[j]-objective_reference),energy_rank=coarse_rank.get(j,0.),fine_safe=True,minimum_separation_m=fine['minimum_separation_m'],minimum_obstacle_m=float(clear.min()),minimum_sector_m=float(sector.min()),predicted_distance_m=float(distance.sum()),predicted_progress_m=float(progress.sum()),turning_aircraft=turn,speed_adjusting_aircraft=speed,first_commands=delta.copy(),first_positions=path[:,10].copy(),first_speeds=roll['speed'][:,10].copy(),first_headings=roll['heading'][:,10].copy(),choice=choice[j].copy(),fine=fine))
        return dict(obs=obs,entries=entries,incumbent_index=int(incumbent),incumbent_feasible=incsafe,coarse_unique=len(unique),extra_fine=extra_fine,export_seconds=time.perf_counter()-begun,objective_scale=scale,raw_energy_reference=objective_reference,remaining_feasible_m=current_remaining,ids=list(state['ids']),incumbent_fine=incfine)

    def select_pool(self,pool,requested,m,choice,original):
        valid=0<=int(requested)<len(pool['entries']);slot=int(requested) if valid else (next((i for i,x in enumerate(pool['entries']) if x['incumbent']),0) if pool['entries'] else -1)
        if slot>=0:
            entry=pool['entries'][slot];index=entry['index'];self._selected_fine=entry['fine'];assert entry['fine_safe'] and m['both_ok'][index]
        else:index=original;self._selected_fine=pool['incumbent_fine']
        self._executed_slot=slot;self._override=not valid and bool(pool['entries']);return index,choice[index]

    def execute(self,state,action,commit=True):
        assert self._prepared_time==state['time'],'Prepared candidate state is stale'
        resumed=time.perf_counter()
        if self._cached_result is not None:
            result=self._cached_result;self._cached_result=None;self._executed_slot=-1;self._override=False
        else:
            gen=self._pending;self._pending=None
            try:gen.send((int(self._requested),float(self._inference_seconds)));raise AssertionError('Unexpected second yield')
            except StopIteration as done:result=done.value
        chosen,detail=result;pool=self._pool;slot=self._executed_slot;entries=[{k:v for k,v in e.items() if k!='fine'} for e in pool['entries']]
        row=dict(time=float(state['time']),ids=list(state['ids']),valid_count=len(entries),distinct_coarse_count=pool['coarse_unique'],incumbent_feasible=pool['incumbent_feasible'],sampled_slot=int(self._requested),executed_slot=slot,safety_override=self._override,no_safe_fallback=not bool(entries),selected_incumbent=slot>=0 and entries[slot]['incumbent'],extra_fine_checks=pool['extra_fine'],generation_seconds=pool['generation_seconds'],export_seconds=pool['export_seconds'],inference_seconds=self._inference_seconds,decision_seconds=detail['decision_s'],selected_objective=entries[slot]['objective'] if slot>=0 else None,selected_objective_gap=entries[slot]['objective_gap'] if slot>=0 else None,candidates=entries,**self._policy_info)
        self.r19_rows.append(row);self.r19_observations.append(pool['obs']);self._last_selection=row
        full=self._prepared_seconds+self._inference_seconds+time.perf_counter()-resumed;old=detail['decision_s'];detail['decision_s']=full;row['decision_seconds']=full
        self.joint_rows[-1]['total_seconds']=full;self.joint_rows[-1]['overrun']=full>2;self.r10_totals['overruns']+=int(full>2)-int(old>2)
        return result
