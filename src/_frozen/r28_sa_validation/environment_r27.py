import r27_boot
from r27_boot import *
import copy,types,gzip
import numpy as np,pandas as pd
from environment_r10 import R10Env
from gymnasium.utils import seeding
from controller_r27 import R27SA
import benchmark
get_benchmarks=types.FunctionType(benchmark.get_benchmarks.__code__,dict(benchmark.get_benchmarks.__globals__,ROOT=ROOT),'get_benchmarks')
reset_cached=types.FunctionType(R10Env.reset.__code__,dict(R10Env.reset.__globals__,get_benchmarks=get_benchmarks),argdefs=R10Env.reset.__defaults__,closure=R10Env.reset.__closure__)
class CandidateEnv(R10Env):
    def __init__(self,stream=TRAIN_STREAM,record_dir=None,start=0,tag='R27-PPO',panel='training'):
        self.stream=stream;self.first_start=start;self.tag=tag;self.panel=panel
        super().__init__('sa',stream,variant='R10-C',shadow=False,record_dir=record_dir,audit_stride=0)
    def reset(self,**kwargs):
        e=self.env
        e.last_summary=None # isolate episode logging; no change to dynamics/actions
        if self.first_start:
            e.base._np_random,_=seeding.np_random(self.stream)
            for _ in range(self.first_start):e.base.scenario_generator.generate(e.base._np_random)
            e.seeded=True;e.episode_index=self.first_start-1;self.first_start=0
        native,info=reset_cached(self,**kwargs);e=self.env;e.controller.__class__=R27SA;e.controller.initialize_r27(e);self.training_reward=0.;self.training_rows=[];self._phi=self.phi();dump(e.folder/'r27_benchmark.json',self.benchmark)
        return e.controller.prepare(e.state,native),info
    def phi(self):
        e=self.env
        if not e.state['ids']:return 0.
        rem=float(e.controller.nav.query(e.state['ids'][0],e.state['p'][0])[0]);return -.01*min(400000,rem)/165.5846750214427
    def step(self,slot,inference_seconds=0.,policy_info=None):
        e=self.env;c=e.controller;before=copy.deepcopy(e.final_infos);c._requested=int(slot);c._inference=float(inference_seconds);c._meta=policy_info or {};clock=e.state['time']
        native,official,term,trunc,info=super().step(np.zeros(3));done=bool(term or trunc);delta=lambda k:sum(e.final_infos[a][k]-before[a][k] for a in before)
        base=-.01*delta('flight_time')-delta('intrusion_time')-delta('time_in_restricted_area')-delta('time_outside_sector')+2*delta('waypoint_reached')-20*(sum(not x['waypoint_reached'] for x in e.final_infos.values()) if done else 0)
        nxt=0 if done else self.phi();reward=base+.99*nxt-self._phi;self._phi=nxt;self.training_reward+=reward;self.training_rows.append(dict(time=clock,reward=reward,base=base,official_reward=official));info=dict(info,selection=c._last_selection,official_reward=official,base_reward=base,bootstrap_terminal=done)
        if done:self.save_extra();info['summary']=copy.deepcopy(e.last_summary);obs={k:np.zeros_like(v) for k,v in c.pool['obs'].items()}
        else:obs=c.prepare(e.state,native)
        return obs,float(reward),done,False,info
    def save_extra(self):
        e=self.env;c=e.controller
        if not e.folder:return
        with gzip.open(e.folder/'selection.json.gz','wt') as f:json.dump(clean(c.rows),f)
        pd.DataFrame(self.training_rows).to_csv(e.folder/'training_reward.csv',index=False)
        if c.observations:np.savez_compressed(e.folder/'candidate_observations.npz',**{k:np.stack([x[k] for x in c.observations]) for k in c.observations[0]})
        if getattr(e,'last_summary',None) and e.last_summary['scene_sha256']==e.scene_sha:e.last_summary.update(tag=self.tag,panel=self.panel,training_episode_reward=self.training_reward,stream_seed=self.stream,policy_state_dimension=135,candidate_feature_dimension=25);dump(e.folder/'summary.json',e.last_summary)
    def close(self):
        e=self.env
        if getattr(e,'ready',False) and hasattr(e.controller,'rows'):
            self.save_extra()
            if e.folder and not (e.folder/'summary.json').exists():pd.DataFrame(e.trace).to_csv(e.folder/'trajectories.csv.gz',index=False);dump(e.folder/'incomplete.json',dict(utc=utc(),native_time=e.clock(),reason='bounded rollout or evaluation cutoff'))
        return super().close()
