"""Native simulator and metrics unchanged; optional separate safety training reward."""
import r6_boot
from r6_boot import dump
import copy
import numpy as np
import pandas as pd
from compact_observation import CompactEnv
from risk_controller import RiskSA,RiskMA,RiskGeometry,PROFILES
from geometry import signed
from core.tools import kwikqdrdist
from run_experiments import deadlock_flags

class R6Env(CompactEnv):
    def __init__(self,kind='sa',stream_seed=None,profile='SD5',reward_mode='stock',**kwargs):
        super().__init__(kind,stream_seed,variant='velocity',**kwargs);self.profile=profile;self.reward_mode=reward_mode
        # Passive renderer records native1 Hz states without a graphical window.
        self.env.base.render_mode='human'
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs);e=self.env;conf=PROFILES[self.profile]
        if conf['penalty']:
            e.controller.close();e.geo=RiskGeometry(e.project(e.scene.sector),[e.project(o.vertices) for o in e.scene.obstacles])
            e.controller=(RiskSA if e.kind=='sa' else RiskMA)(e.geo,e.goals)
        else:e.controller.__class__=RiskSA if e.kind=='sa' else RiskMA
        e.controller.conf=conf.copy();self.audit_rows=[];self.component_rows=[];self.snapshots=[];self.parameter_rows=[]
        self.safety_return=0.;self.reward_rows=[];self.maximum_depth={a:0. for a in e.controlled};self.minimum_separation={a:np.inf for a in e.controlled};self.prediction_errors=[]
        return obs,info
    def step(self,action):
        e=self.env;s=copy.deepcopy(e.state);old=copy.deepcopy(e.final_infos);before=len(e.trace)
        if e.record_dir and int(s['time'])%60==0:self.snapshots.append(copy.deepcopy(dict(**s,previous=e.controller.previous,history=e.controller.history,last=e.controller.last)))
        commands,detail=e.commands(action);native,r,term,trunc,info=e.step_commands(commands,detail)
        newrows=e.trace[before:];severity=0.;actual_min=np.inf;actual_depth=0.;actual_restricted=0.
        grouped={}
        for row in newrows:grouped.setdefault(row['time'],[]).append(row)
        for t,rows in grouped.items():
            ll=np.array([[x['lat'],x['lon']] for x in rows]);distance=kwikqdrdist(ll[:,0,None],ll[:,1,None],ll[None,:,0],ll[None,:,1])[1]*1852;np.fill_diagonal(distance,np.inf)
            points=e.project(ll);depth=np.maximum(0,-signed(points,e.geo.obstacle))
            for i,row in enumerate(rows):
                a=row['agent']
                if a not in self.maximum_depth:continue
                sep=float(distance[i].min());self.minimum_separation[a]=min(self.minimum_separation[a],sep);self.maximum_depth[a]=max(self.maximum_depth[a],float(depth[i]))
                actual_min=min(actual_min,sep);actual_depth=max(actual_depth,float(depth[i]));severity+=np.maximum(0,1-distance[i]/9260).dot(np.maximum(0,1-distance[i]/9260))
                actual_restricted+=depth[i]>0
        final=e.final_infos;n=e.n_initial
        delta=lambda key:sum(final[a][key]-old[a][key] for a in old)/n
        arrived=delta('waypoint_reached');static=delta('time_in_restricted_area');intrusion=delta('intrusion_time');outside=delta('time_outside_sector');flight=delta('flight_time')
        failure=sum(1-m['waypoint_reached'] for m in final.values())/n if term or trunc else 0.
        safety=100*arrived-10*static-10*intrusion-10*severity/n-10*outside-.02*flight-100*failure
        self.safety_return+=safety
        self.reward_rows.append(dict(time=s['time'],stock_reward=r,safety_reward=safety,arrivals=arrived,restricted_s=static,intrusion_s=intrusion,severity_s=severity/n,outside_s=outside,flight_s=flight,terminal_nonarrival=failure))
        latest={row['agent']:row for row in newrows};errors=[]
        for a,predicted in detail['predicted_first_positions'].items():
            if a in latest:
                row=latest[a];error=float(np.linalg.norm(e.project([row['lat'],row['lon']])-predicted));errors.append(error);self.prediction_errors.append(error)
        audit=copy.deepcopy(detail['audit']);parts=audit.pop('cost_components')
        audit.update(time=s['time'],profile=self.profile,projected=detail['override'],projection_aircraft_fraction=detail['override_aircraft_fraction'],
            actual_minimum_separation_m=actual_min,actual_maximum_penetration_m=actual_depth,actual_restricted_samples=actual_restricted,
            native_interval_intrusion_s=intrusion,native_interval_restricted_s=static,native_interval_outside_s=outside,
            prediction_endpoint_max_error_m=max(errors,default=0),predicted_safe_realized_unsafe=bool((audit['selected_predicted_separation_m'] is None or audit['selected_predicted_separation_m']>=9260) and audit['selected_predicted_restricted_s']<1e-7 and (intrusion>0 or static>0)),
            pair_type='controlled_vs_scripted' if e.kind=='sa' else 'jointly_controlled',controller_seconds=detail['decision_s'])
        self.audit_rows.append(audit);self.component_rows.append(dict(time=s['time'],**parts))
        for i,a in enumerate(s['ids'][:1] if e.kind=='sa' else s['ids']):
            pars=detail['parameters'][i]
            self.parameter_rows.append(dict(time=s['time'],agent=a,alpha=float(pars[0]),second_parameter=float(pars[1]),beta=float(pars[2]),
                projected=bool(np.any(np.abs(detail['proposed_commands'][i]-detail['executed_commands'][i])>1e-7)),
                **{key:float(value[i]) for key,value in detail['field_components'].items()}))
        if term or trunc:
            summary=e.last_summary;metrics=list(final.values());unsafe=np.array([m['intrusion_time']>0 or m['time_in_restricted_area']>0 or m['time_outside_sector']>0 for m in metrics]);stagnation=[]
            for a in e.controlled:
                samples=[x for x in e.trace if x['agent']==a and np.isclose(x['time']%10,0)];times=np.array([x['time'] for x in samples]);points=e.project([[x['lat'],x['lon']] for x in samples])
                flags,_=deadlock_flags(times,np.linalg.norm(points-e.goals[a],axis=1));durations=np.minimum(10,np.maximum(0,np.diff(np.r_[times,final[a]['flight_time']])));stagnation.append((bool(flags.any()),float(durations[flags].sum())))
            summary.update(profile=self.profile,variant=self.profile,reward_mode=self.reward_mode,stock_episode_reward=summary['episode_reward'],safety_episode_reward=self.safety_return,
                safe_aircraft_fraction=float(1-unsafe.mean()),safe_scenario=bool(not unsafe.any()),unsafe_aircraft_fraction=float(unsafe.mean()),safe_arrival_fraction=float(np.mean([m['waypoint_reached'] and not u for m,u in zip(metrics,unsafe)])),
                separation_violation_aircraft_fraction=float(np.mean([m['intrusion_time']>0 for m in metrics])),max_intrusion_s=max(m['intrusion_time'] for m in metrics),max_restricted_s=max(m['time_in_restricted_area'] for m in metrics),
                maximum_obstacle_penetration_m=max(self.maximum_depth.values()),per_aircraft_minimum_separation_m=self.minimum_separation,per_aircraft_maximum_penetration_m=self.maximum_depth,
                stagnation_aircraft_fraction=float(np.mean([x[0] for x in stagnation])),stagnation_mean_duration_s=float(np.mean([x[1] for x in stagnation])),
                emergency_fallback_fraction=float(np.mean([x['emergency'] for x in self.audit_rows])),no_safe_candidate_fraction=float(np.mean([x['both_safe_candidates']==0 for x in self.audit_rows])),
                safer_candidate_rejected_count=sum(x['safer_candidate_rejected'] for x in self.audit_rows),predicted_safe_realized_unsafe_count=sum(x['predicted_safe_realized_unsafe'] for x in self.audit_rows),
                maximum_prediction_endpoint_error_m=max(self.prediction_errors,default=0),median_prediction_endpoint_error_m=float(np.median(self.prediction_errors)),trace_sampling_seconds=1,
                split='reused_official_development_panel',observation_dimension=self.observation_space.shape[0])
            if e.record_dir:
                pd.DataFrame(self.audit_rows).to_csv(e.folder/'candidate_audit.csv.gz',index=False);pd.DataFrame(self.component_rows).to_csv(e.folder/'trajectory_cost_components.csv.gz',index=False)
                pd.DataFrame(self.parameter_rows).to_csv(e.folder/'interaction_decisions.csv.gz',index=False);pd.DataFrame(self.reward_rows).to_csv(e.folder/'reward_components.csv.gz',index=False);dump(e.folder/'snapshots.json',self.snapshots);dump(e.folder/'summary.json',summary)
            if self.reward_mode=='safety':
                summary=copy.deepcopy(summary);summary['episode_reward']=self.safety_return;info['episode_metrics']=summary
        obs=np.zeros(self.observation_space.shape,np.float32) if term else self.compact()
        return obs,(safety if self.reward_mode=='safety' else r),term,trunc,info
