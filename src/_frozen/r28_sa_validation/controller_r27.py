"""Ownship-only R16-B library with observed-traffic candidate selection."""
import r27_boot
from r27_boot import *
import copy,inspect,textwrap,types
import numpy as np,shapely
from controller_r16 import R16SA,hard_horizon
from controller_r10 import R10Mixin
from geometry import signed
from geometry_r15 import geometry_metrics
import prediction_r18 as prediction

OWN_FEATURES=['north/100km','east/100km','goal_delta_n/100km','goal_delta_e/100km','TAS/170','cos_heading','sin_heading','feasible_remaining/200km','euclidean_remaining/200km','obstacle_clearance/10km','sector_margin/20km','previous_heading_action','previous_speed_action','time/3000','controlled_flag']
TRAFFIC_FEATURES=['relative_n/100km','relative_e/100km','relative_velocity_n/170','relative_velocity_e/170','TAS/170','cos_heading','sin_heading','distance/20km','CPA_distance/20km','CPA_time/180','present','controlled_flag']
CANDIDATE_FEATURES=['energy/20000','energy_gap/scale','terminal_seconds/2000','flight_seconds/180','static_adaptive/1000','dynamic_adaptive/1000','boundary/1000','static_mandatory/1000','dynamic_mandatory/1000','predicted_min_separation/20km','obstacle_clearance/10km','sector_margin/20km','distance/20km','feasible_progress/20km','terminal_n/100km','terminal_e/100km','terminal_TAS/170','terminal_heading_cos','terminal_heading_sin','first_heading_action','first_speed_action','incumbent','temporal','spatial','hybrid']
GLOBAL_SIZE=len(OWN_FEATURES)+10*len(TRAFFIC_FEATURES);CANDIDATE_SIZE=len(CANDIDATE_FEATURES)
source=textwrap.dedent(inspect.getsource(R10Mixin.execute)).replace('def execute(','def search_generator(',1)
source=source.replace('for i in order:','for i in []:') # no coordinate search for one controllable aircraft
needle='    p=bp[bestchoice,np.arange(n)];d=bd[bestchoice,np.arange(n)];u=bu[bestchoice,np.arange(n)];chosen=plans_from_arrays(p,d,u,ids)'
assert source.count(needle)==1
source=source.replace(needle,"""    pool=self.export_pool(state,bp,bd,bu,specs,m,choice,bestindex)
    self._prepared_seconds=time.perf_counter()-started
    requested,inference=yield pool
    started=time.perf_counter()-self._prepared_seconds-inference
    self._slot=int(requested) if 0<=int(requested)<len(pool['entries']) else (0 if pool['entries'] else -1)
    if self._slot>=0:bestindex=pool['entries'][self._slot]['index'];bestchoice=choice[bestindex]
"""+needle)
ns=dict(R10Mixin.execute.__globals__,HorizonMixin=types.SimpleNamespace(execute=hard_horizon));exec(compile(source,'r27_sa_search','exec'),ns)

class R27SA(R16SA):
    search_generator=ns['search_generator']
    def initialize_r27(self,e):
        self.initialize_r16('R16-B',e);prediction.configure(e.scene.center);prediction.install()
        self.rows=[];self.observations=[];self.r15_predictions=[];self._pending=None;self._cached=None;self._requested=0;self._inference=0.;self._meta={}
    def global_features(self,s):
        p=s['p'][0];a=s['ids'][0];goal=self.goals[a];h=np.radians(s['h'][0]);rem=float(self.nav.query(a,p)[0]);last=self.last.get(a,np.zeros(2))
        own=[*(p/100000),*((goal-p)/100000),s['v'][0]/170,np.cos(h),np.sin(h),rem/200000,np.linalg.norm(goal-p)/200000,float(signed(p,self.geo.obstacle))/10000,float(signed(p,self.geo.sector,True))/20000,*last,s['time']/3000,1]
        traffic=np.zeros((10,len(TRAFFIC_FEATURES)))
        for j,i in enumerate(sorted(range(1,len(s['ids'])),key=lambda i:np.linalg.norm(s['p'][i]-p))[:10]):
            dp=s['p'][i]-p;dv=s['velocity'][i]-s['velocity'][0];tc=np.clip(-np.dot(dp,dv)/max(np.dot(dv,dv),1e-9),0,180);hh=np.radians(s['h'][i])
            traffic[j]=[* (dp/100000),*(dv/170),s['v'][i]/170,np.cos(hh),np.sin(hh),np.linalg.norm(dp)/20000,np.linalg.norm(dp+tc*dv)/20000,tc/180,1,0]
        return np.nan_to_num(np.clip(np.r_[own,traffic.ravel()],-10,10),nan=0,posinf=10,neginf=-10).astype(np.float32)
    def blank(self,s):return dict(global_state=self.global_features(s),candidates=np.zeros((K,CANDIDATE_SIZE),np.float32),mask=np.zeros(K,bool),prior=np.zeros(K,np.float32))
    def prepare(self,s,native=None):
        self.nav.reset();self.viability_cache={};self._meta={};self._pending=self.search_generator(s,np.zeros(3),True);begun=time.perf_counter()
        try:self.pool=next(self._pending)
        except StopIteration as end:self._cached=end.value;self._pending=None;self.pool=dict(obs=self.blank(s),entries=[],coarse_count=0);self._prepared_seconds=time.perf_counter()-begun
        self._prepared_time=s['time'];return self.pool['obs']
    def export_pool(self,s,bp,bd,bu,specs,m,choice,inc):
        obs=self.blank(s);entries=[];seen=set();energy=m['objective'];safe=np.flatnonzero(m['both_ok']&np.isfinite(energy));ordered=([inc] if inc in safe else [])+[int(j) for j in sorted(safe,key=lambda j:energy[j]) if j!=inc]
        scale=max(10.,float(np.median(np.abs(energy[safe]-energy[inc])))) if len(safe) and np.isfinite(energy[inc]) else 100.;a=s['ids'][0];remaining=float(self.nav.query(a,s['p'][0])[0])
        for j in ordered:
            if len(entries)>=K:break
            design=choice[j,0];u=bu[design,0].copy();u[0]=prediction.canonical_commands(s['h'][:1],u[:1])[0];sig=tuple(np.round(u[0],5))
            if sig in seen:continue
            seen.add(sig);ss={k:s[k][:1] for k in ['p','h','v']};roll=prediction.rollout(ss,u[None],np.array([self.goals[a]]));path=roll['path'];dt=roll['dt'];gm=geometry_metrics(path[None],dt[None],self.geo.obstacle,500.)
            line=shapely.linestrings(np.stack([path[0,:-1],path[0,1:]],-2));live=dt[0]>0;sector=bool(np.all(shapely.covers(self.geo.sector,line[live])))
            traffic=s['p'][1:,None,:]+np.arange(path.shape[1])[None,:,None]*s['velocity'][1:,None,:]
            sep=np.linalg.norm(path[0][None]-traffic,axis=-1);live_points=np.r_[True,live];minimum=float(sep[:,live_points].min()) if sep.size else 1e6
            if not(gm['geometric_safe'][0] and sector and minimum>=11000):continue
            clear=float(shapely.distance(line[live],self.geo.obstacle).min()) if live.any() else float(gm['geometric_clearance'][0]);margin=float(shapely.distance(line[live],self.geo.sector.boundary).min()) if live.any() else 0
            terminal=0. if dt.sum()<self.r10_horizon else float(self.nav.query(a,path[0,-1])[0]);distance=float(np.linalg.norm(np.diff(path[0],axis=0),axis=1).sum());h=np.radians(roll['heading'][0,-1]);family=specs[design][0]['family'];slot=len(entries);gap=max(0,float(energy[j]-energy[inc]))/scale if np.isfinite(energy[inc]) else 0
            vals=[energy[j]/20000,gap,m['terminal_s'][j]/2000,m['flight_s'][j]/180,*[m[k][j]/1000 for k in ['static_adaptive','dynamic_adaptive','boundary','static_mandatory','dynamic_mandatory']],minimum/20000,clear/10000,margin/20000,distance/20000,(remaining-terminal)/20000,*(path[0,-1]/100000),roll['speed'][0,-1]/170,np.cos(h),np.sin(h),*u[0],float(slot==0),*[float(family==x) for x in ['temporal','spatial','hybrid']]]
            obs['candidates'][slot]=np.nan_to_num(np.clip(vals,-10,10),nan=0,posinf=10,neginf=-10);obs['mask'][slot]=True;obs['prior'][slot]=.05 if slot==0 else -float(np.clip(gap,0,3))
            bu[design,0]=roll['commands'][0];entries.append(dict(index=int(j),family=family,label=specs[design][0]['label'],objective=float(energy[j]),gap=float(energy[j]-energy[inc]) if np.isfinite(energy[inc]) else 0,command=u[0].tolist(),minimum_separation_m=minimum,minimum_clearance_m=clear,incumbent=slot==0))
        return dict(obs=obs,entries=entries,coarse_count=len(safe))
    def execute(self,s,action,commit=True):
        assert s['time']==self._prepared_time;begun=time.perf_counter()
        if self._cached is not None:result=self._cached;self._cached=None;self._slot=-1
        else:
            gen=self._pending;self._pending=None
            try:gen.send((self._requested,self._inference));raise AssertionError('second yield')
            except StopIteration as end:result=end.value
        full=self._prepared_seconds+self._inference+time.perf_counter()-begun;result[1]['decision_s']=full
        row=dict(time=s['time'],valid_count=len(self.pool['entries']),selected_incumbent=self._slot==0,no_safe_fallback=not self.pool['entries'],safety_override=False,selected_objective_gap=self.pool['entries'][self._slot]['gap'] if self._slot>=0 else 0,decision_seconds=full,slot=self._slot,candidates=self.pool['entries'],**self._meta)
        self.rows.append(row);self.observations.append(self.pool['obs']);self._last_selection=row;return result
