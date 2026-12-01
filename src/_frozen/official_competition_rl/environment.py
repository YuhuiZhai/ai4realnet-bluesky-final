"""Gym joint-control wrapper around unmodified official reset/step/reward/metrics."""
import bootstrap
from bootstrap import OUT,METRICS,clean,dump,append
import copy,time,dataclasses,hashlib,json
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import bluesky as bs
import bluesky_gym
from bluesky_gym.envs.competition_env import CompetitionEnv
from bluesky_zoo.competition.competition import CompetitionZooEnv
from core.tools import kwikqdrdist
from geometry import Geometry
from continuous import ContinuousController,MAX_AIRCRAFT,FEATURES,parameters
from calibrated_predictor import advance
from joint import evaluate_joint
from single_agent import SingleController
from scenes import project_scene
from run_experiments import deadlock_flags

def scene_fingerprint(scene):
    record=clean(dataclasses.asdict(scene))
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class PassiveMA(CompetitionZooEnv):
    def _get_obs(self,a):
        if getattr(self,'capture',None):self.capture()
        return super()._get_obs(a)
    def _render_frame(self):
        if getattr(self,'capture',None):self.capture()

class PassiveSA(CompetitionEnv):
    def _get_obs(self,a):
        if getattr(self,'capture',None):self.capture()
        return super()._get_obs(a)
    def _render_frame(self):
        if getattr(self,'capture',None):self.capture()

class OfficialEnergyEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,kind='ma',stream_seed=None,record_dir=None,controller_mode='energy',audit_stride=64):
        super().__init__();assert kind in ('sa','ma')
        self.kind=kind;self.stream_seed=stream_seed;self.seeded=False;self.episode_index=-1
        self.record_dir=Path(record_dir) if record_dir else None;self.controller_mode=controller_mode;self.audit_stride=audit_stride
        self.base=PassiveMA() if kind=='ma' else PassiveSA()
        self.base.capture=self.capture
        self.base.render_mode='human' if self.record_dir else None
        self.action_space=spaces.Box(-1,1,(48 if kind=='ma' else 3,),np.float32)
        self.observation_space=spaces.Box(-10,10,(MAX_AIRCRAFT*FEATURES,),np.float32)
        self.controller=None;self.ready=False;self.total_joint_steps=0;self.total_aircraft_transitions=0;self.total_episodes=0
        self.last_summary=None;self.inference_seconds=0.;self.trace=[];self.last_sample=None
        assert self.base._fixed_scenario is None
        assert self.base.n_obstacles==5 and self.base.episode_time_limit==3000 and self.base.action_frequency==10
        assert self.base.intrusion_distance==5 and self.base.distance_margin==5
        assert (self.base.n_agents if kind=='ma' else self.base.n_intruders)==10
    def clock(self):return float(self.base.sim_time if self.kind=='ma' else self.base.metrics[self.base.agent]['flight_time'])
    def capture(self):
        if not self.ready:return
        t=self.clock()
        if t==self.last_sample:return
        self.last_sample=t
        ids=list(self.base.agents) if self.kind=='ma' else [self.base.agent]+list(self.base.intruder_ids)
        for a in ids:
            j=bs.traf.id2idx(a)
            if j<0:continue
            self.trace.append(dict(time=t,agent=a,controlled=a in self.controlled,lat=float(bs.traf.lat[j]),lon=float(bs.traf.lon[j]),heading=float(bs.traf.hdg[j]),speed=float(bs.traf.tas[j]),vn=float(bs.traf.gsnorth[j]),ve=float(bs.traf.gseast[j])))
    def observed(self,ids=None):
        if ids is None:ids=list(self.base.agents) if self.kind=='ma' else [self.base.agent]+list(self.base.intruder_ids)
        ids=[a for a in ids if bs.traf.id2idx(a)>=0];ix=np.array([bs.traf.id2idx(a) for a in ids],dtype=int)
        ratio=bs.traf.tas[ix]/np.maximum(bs.traf.cas[ix],1e-9);angle=np.radians(bs.traf.trk[ix])
        return dict(ids=ids,p=self.project(np.c_[bs.traf.lat[ix],bs.traf.lon[ix]]),h=bs.traf.hdg[ix].copy(),v=bs.traf.tas[ix].copy(),
                    cas=bs.traf.cas[ix].copy(),ratio=ratio,velocity=bs.traf.gs[ix,None]*np.c_[np.cos(angle),np.sin(angle)],
                    increment=self.base.d_speed/1.94384*ratio,vmin=bs.traf.perf.vmin[ix]*ratio,vmax=bs.traf.perf.vmax[ix]*ratio,time=self.clock())
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.ready=False
        if self.controller:self.controller.close()
        # Only first reset seeds each RNG stream. Subsequent episodes use reset(None).
        actual_seed=self.stream_seed if not self.seeded and self.stream_seed is not None else seed
        if self.seeded and seed is None:actual_seed=None
        native_obs,native_info=self.base.reset(seed=actual_seed)
        self.seeded=True;self.episode_index+=1;self.scene=self.base.scenario
        self.scene_sha=scene_fingerprint(self.scene);self.controlled=[a.ac_id for a in self.scene.agents];self.n_initial=len(self.controlled)
        assert self.n_initial==(10 if self.kind=='ma' else 1)
        assert len(self.scene.intruder_routes)==(0 if self.kind=='ma' else 10)
        self.project,sector,obstacles,self.goals=project_scene(self.scene)
        self.geo=Geometry(sector,obstacles)
        self.controller=(ContinuousController if self.kind=='ma' else SingleController)(self.geo,self.goals)
        self.trace=[];self.last_sample=None;self.ready=True;self.capture()
        self.initial_infos=copy.deepcopy(self.base.metrics);self.final_infos=copy.deepcopy(self.initial_infos)
        self.return_=0.;self.epochs=[];self.parameters=[];self.decisions=[];self.started=time.perf_counter();self.episode_aircraft_transitions=0
        self.state=self.observed();self.last_native_obs=native_obs;self.last_native_info=native_info
        self.folder=self.record_dir/f'episode_{self.episode_index:04d}' if self.record_dir else None
        if self.folder:
            if (self.folder/'summary.json').exists():raise FileExistsError(self.folder)
            dump(self.folder/'scene.json',dict(episode_index=self.episode_index,sha256=self.scene_sha,stream_seed=self.stream_seed,scene=dataclasses.asdict(self.scene)))
        obs=self.controller.observation(self.state)
        assert self.observation_space.contains(obs)
        return obs,dict(scene_sha256=self.scene_sha,episode_index=self.episode_index)
    def commands(self,action):
        if self.controller_mode=='neutral':
            n=self.n_initial if self.kind=='sa' else len(self.state['ids']);u=np.zeros((n,2));pars=np.ones((n,3));pars[:,2]=0
            return {a:u[i] for i,a in enumerate(self.state['ids'][:n])},dict(parameters=pars,executed_commands=u,proposed_commands=u,override=False,override_aircraft_fraction=0.,fallback_called=False,decision_s=0.)
        if self.controller_mode=='D3_cal':
            if self.kind!='ma':raise ValueError('Unmodified D3_cal assumes controllable peers; not compatible with scripted-intruder SA.')
            start=time.perf_counter();self.controller.fallback.priority_policy(copy.deepcopy(self.state));plans=self.controller.fallback.selected_plans
            u=np.array([plans[a]['commands'][0] for a in self.state['ids']]);pars=np.c_[np.ones(len(u)),np.ones(len(u)),np.zeros(len(u))]
            detail=dict(parameters=pars,executed_commands=u,proposed_commands=u,override=False,override_aircraft_fraction=0.,fallback_called=False,decision_s=time.perf_counter()-start)
        else:plans,detail=self.controller.execute(self.state,action)
        return {a:p['commands'][0].astype(np.float32) for a,p in plans.items()},detail
    def step(self,action):
        commands,detail=self.commands(action);sampled=False;verified=False
        if self.controller_mode=='energy' and self.audit_stride and self.total_joint_steps%self.audit_stride==0:
            sampled=True;alt=np.array(action).copy().reshape(-1,3);alt[:,2]=np.clip(alt[:,2]+.15,-1,1)
            if self.kind=='ma':
                proposal=self.controller.proposal(self.state,parameters(alt,self.state));metrics=evaluate_joint(proposal,self.geo,self.controller.values,60)
            else:
                pars=np.r_[np.exp(np.log(4)*alt[0,:2]),alt[0,2]];proposal=self.controller.proposal(self.state,pars);metrics=self.controller.evaluate(proposal,self.state)
            ids=list(commands);n=len(ids);au=np.array([proposal[a]['commands'][0] for a in ids]);s=self.state
            ep=advance(s['p'][:n],s['h'][:n],s['v'][:n],detail['executed_commands'],s['increment'][:n],s['vmin'][:n],s['vmax'][:n])[0]
            ap=advance(s['p'][:n],s['h'][:n],s['v'][:n],au,s['increment'][:n],s['vmin'][:n],s['vmax'][:n])[0]
            verified=bool(not metrics['any_violation'] and np.max(np.abs(ap-ep))>1e-4)
        return self.step_commands(commands,detail,sampled,verified)
    def step_commands(self,commands,detail,sampled=False,verified=False):
        s=self.state;ids=list(commands);n=len(ids);before={a:dict(self.base.metrics[a]) for a in ids}
        for i,a in enumerate(ids):
            pars=detail['parameters'][i];self.parameters.append(pars)
            if self.record_dir:self.decisions.append(dict(time=s['time'],agent=a,alpha=float(pars[0]),second_parameter=float(pars[1]),beta=float(pars[2]),heading_command=float(commands[a][0]),speed_command=float(commands[a][1])))
        if self.kind=='ma':
            native,rewards,terms,truncs,infos=self.base.step(commands);reward=sum(rewards.values())/self.n_initial
            done=not self.base.agents;truncated=done and any(truncs.values());terminated=done and not truncated
            terminal_ids=[a for a in ids if not terms[a]]
        else:
            native,reward,terminated,truncated,info=self.base.step(commands[self.base.agent]);infos={self.base.agent:info};done=terminated or truncated;terminal_ids=None
        self.final_infos.update(copy.deepcopy(infos));self.last_native_obs=native;self.last_native_info=infos;self.return_+=reward
        delta=sum(infos[a]['total_reward']-before[a]['total_reward'] for a in ids)/self.n_initial
        np.testing.assert_allclose(reward,delta,atol=1e-8)
        self.total_joint_steps+=1;self.total_aircraft_transitions+=n;self.episode_aircraft_transitions+=n
        epoch=dict(time=s['time'],reward=reward,active_aircraft=n,safety_override=detail['override'],override_aircraft_fraction=detail['override_aircraft_fraction'],
                   decision_s=detail['decision_s']+self.inference_seconds,choice_sampled=sampled,choice_verified=verified)
        self.epochs.append(epoch);self.inference_seconds=0
        info={'audit':epoch}
        if done:
            if truncated:
                self.state=self.observed(terminal_ids);obs=self.controller.observation(self.state)
            else:obs=np.zeros(self.observation_space.shape,np.float32)
            self.total_episodes+=1;info['episode_metrics']=self.finish()
            return obs,float(reward),bool(terminated),bool(truncated),info
        self.state=self.observed();obs=self.controller.observation(self.state)
        assert self.observation_space.contains(obs)
        return obs,float(reward),False,False,info
    def finish(self):
        means={k:sum(v[k] for v in self.final_infos.values())/self.n_initial for k in METRICS}
        initial=sum(v['total_reward'] for v in self.initial_infos.values())/self.n_initial
        np.testing.assert_allclose(self.return_+initial,means['total_reward'],atol=1e-7)
        dead_seconds=0.;dead_events=0;minimum=np.inf
        for a in self.controlled:
            rows=[r for r in self.trace if r['agent']==a];t=np.array([r['time'] for r in rows]);p=self.project([[r['lat'],r['lon']] for r in rows]);d=np.linalg.norm(p-self.goals[a],axis=1)
            keep=np.isclose(np.mod(t,10),0);t=t[keep];d=d[keep]
            flags,_=deadlock_flags(t,d);dt=np.minimum(10,np.maximum(0,np.diff(np.r_[t,self.final_infos[a]['flight_time']])))
            dead_seconds+=dt[flags].sum();dead_events+=int(np.sum(flags&~np.r_[False,flags[:-1]]))
        grouped={}
        for r in self.trace:grouped.setdefault(r['time'],[]).append(r)
        for rows in grouped.values():
            ll=np.array([[r['lat'],r['lon']] for r in rows]);ds=kwikqdrdist(ll[:,0,None],ll[:,1,None],ll[None,:,0],ll[None,:,1])[1]*1852;np.fill_diagonal(ds,np.inf)
            mask=np.array([r['controlled'] for r in rows]);minimum=min(minimum,ds[mask].min(initial=np.inf))
        pars=np.asarray(self.parameters);e=self.epochs
        summary=dict(kind=self.kind,episode_index=self.episode_index,stream_seed=self.stream_seed,scene_sha256=self.scene_sha,
                     metric_means=means,aircraft_metrics=self.final_infos,arrival_rate=means['waypoint_reached'],episode_reward=self.return_,
                     mean_flight_time_s=means['flight_time'],maximum_flight_time_s=max(v['flight_time'] for v in self.final_infos.values()),
                     joint_environment_steps=len(e),individual_aircraft_transitions=self.episode_aircraft_transitions,
                     deadlock_aircraft_seconds=dead_seconds,deadlock_events=dead_events,deadlock_episode=dead_events>0,
                     minimum_observed_separation_m=minimum,safety_intervention_fraction=np.mean([r['safety_override'] for r in e]),
                     authority_probes=sum(r['choice_sampled'] for r in e),verified_choices=sum(r['choice_verified'] for r in e),
                     inference_median_s=np.median([r['decision_s'] for r in e]),inference_p95_s=np.quantile([r['decision_s'] for r in e],.95),
                     parameter_mean=pars.mean(0),parameter_std=pars.std(0),parameter_min=pars.min(0),parameter_max=pars.max(0),
                     actual_obstacles=len(self.scene.obstacles),configured_obstacles=5,episode_limit_s=3000,reward_reconciled=True,wall_seconds=time.perf_counter()-self.started)
        if self.folder:
            import pandas as pd
            dump(self.folder/'summary.json',summary);pd.DataFrame(self.trace).to_csv(self.folder/'trajectories.csv.gz',index=False)
            pd.DataFrame(self.decisions).to_csv(self.folder/'decisions.csv',index=False);pd.DataFrame(e).to_csv(self.folder/'epochs.csv',index=False)
        self.last_summary=clean(summary);return self.last_summary
    def close(self):
        if self.controller:self.controller.close();self.controller=None
        self.ready=False;self.base.close()
