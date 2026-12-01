"""Candidate-selection adapter around the unchanged native competition wrapper."""
import r19_boot
from r19_boot import *
import copy,types,gzip
import numpy as np,pandas as pd
from environment_r10 import R10Env
import benchmark
from native_observer import NativeObserver
from gymnasium.utils import seeding
from controller_r19 import R19MA

get_benchmarks=types.FunctionType(benchmark.get_benchmarks.__code__,dict(benchmark.get_benchmarks.__globals__,ROOT=ROOT),'get_benchmarks')
reset_cached=types.FunctionType(R10Env.reset.__code__,dict(R10Env.reset.__globals__,get_benchmarks=get_benchmarks),argdefs=R10Env.reset.__defaults__,closure=R10Env.reset.__closure__)

class CandidateEnv(R10Env):
    def __init__(self,stream=TRAIN_STREAM,record_dir=None,start=0,tag='R19-C',panel='training',prepare=True):
        self.tag=tag;self.panel=panel;self.first_start=start;self.stream=stream;self.native_observer=None;self.prepare_enabled=prepare
        super().__init__('ma',stream,variant='R10-C',shadow=False,record_dir=record_dir,audit_stride=0)
    def reset(self,**kwargs):
        if self.native_observer:self.native_observer.close()
        e=self.env
        if self.first_start:
            e.base._np_random,_=seeding.np_random(self.stream)
            for _ in range(self.first_start):e.base.scenario_generator.generate(e.base._np_random)
            e.seeded=True;e.episode_index=self.first_start-1;self.first_start=0
        native,info=reset_cached(self,**kwargs);e=self.env;c=e.controller;c.__class__=R19MA;c.initialize_r19(e);c.r15_predictions=[];self.native_observer=NativeObserver(e.clock);original=e.capture
        def capture():
            original()
            if e.ready:self.native_observer.capture(e.state['ids'] if hasattr(e,'state') else e.controlled)
        e.base.capture=capture;self.native_observer.capture(e.state['ids']);self.training_reward=0.;self.training_rows=[];self.native_obs=native;self._phi=self.phi();self._reset_started=time.perf_counter()
        return c.prepare(e.state,native),info
    def phi(self):
        e=self.env;c=e.controller
        if not e.state['ids']:return 0.
        remaining=[float(c.nav.query(a,e.state['p'][i:i+1])[0][0]) for i,a in enumerate(e.state['ids'])]
        return -.01*float(np.minimum(np.nan_to_num(remaining,posinf=400000),400000).sum())/165.5846750214427
    def step(self,slot,inference_seconds=0.,policy_info=None):
        e=self.env;c=e.controller;before=copy.deepcopy(e.final_infos);clock=float(e.state['time']);c._requested=int(slot);c._inference_seconds=float(inference_seconds);c._policy_info=policy_info or {}
        native,official,terminated,truncated,info=super().step(np.zeros(48));self.native_obs=native;done=bool(terminated or truncated)
        delta=lambda name:sum(e.final_infos[a][name]-before[a][name] for a in before)
        travel=delta('flight_time');sep=delta('intrusion_time');obstacle=delta('time_in_restricted_area');sector=delta('time_outside_sector');arrivals=delta('waypoint_reached');timeouts=sum(not x['waypoint_reached'] for x in e.final_infos.values()) if done else 0
        base_reward=-.01*travel-sep-obstacle-sector+2*arrivals-20*timeouts;next_phi=0. if done else self.phi();shaping=.99*next_phi-self._phi;reward=base_reward+shaping;self._phi=next_phi;self.training_reward+=reward
        self.training_rows.append(dict(time=clock,training_reward=reward,base_reward=base_reward,potential_shaping=shaping,official_reward=official,travel_aircraft_s=travel,separation_aircraft_s=sep,restricted_aircraft_s=obstacle,sector_aircraft_s=sector,arrivals=arrivals,timeouts=timeouts,native_terminated=terminated,native_truncated=truncated,bootstrap_terminal=done))
        selection=c._last_selection;info=dict(info,selection=selection,official_reward=official,training_reward=reward,base_reward=base_reward,bootstrap_terminal=done)
        if done:
            self.save_extra();info['summary']=copy.deepcopy(e.last_summary);obs={k:np.zeros_like(v) for k,v in c._pool['obs'].items()}
        else:obs=c.prepare(e.state,native)
        return obs,float(reward),done,False,info
    def save_extra(self):
        e=self.env;c=e.controller
        if not e.folder:return
        self.native_observer.save(e.folder)
        for name,rows in [('r15_predictions',c.r15_predictions),('fine_predictions',c.fine_predictions),('augmentation',c.augmentation_rows),('selection',c.r19_rows)]:
            with gzip.open(e.folder/(name+'.json.gz'),'wt',encoding='utf-8',compresslevel=1) as f:json.dump(clean(rows),f,separators=(',',':'))
        for name,rows in [('navigation_progress',c.navigation_rows),('fine_validation',c.fine_rows),('training_reward',self.training_rows)]:pd.DataFrame(rows).to_csv(e.folder/(name+'.csv.gz'),index=False)
        if c.r19_observations:np.savez_compressed(e.folder/'candidate_observations.npz',**{k:np.stack([r[k] for r in c.r19_observations]) for k in c.r19_observations[0]})
        if hasattr(e,'last_summary') and e.last_summary:
            e.last_summary.update(tag=self.tag,panel=self.panel,split=self.panel,policy_seed=POLICY_SEED,training_episode_reward=self.training_reward,selection_decisions=len(c.r19_rows),native_rejected_commands=len(self.native_observer.rejected),finished_utc=utc(),source_hashes={p.name:sha(p) for p in [ROOT/'controller_r19.py',ROOT/'environment_r19.py',ROOT/'r19_boot.py']});dump(e.folder/'summary.json',e.last_summary)
    def close(self):
        if self.native_observer:self.native_observer.close();self.native_observer=None
        return super().close()
