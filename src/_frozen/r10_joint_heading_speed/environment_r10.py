import r10_boot
from r10_boot import ROOT,dump,clean,BASE_PROFILES,HORIZONS
import types,gzip,json
import numpy as np
import pandas as pd
from environment_r7 import R7Env
from controller_r9 import R9SA,R9MA
from controller_r10 import R10SA,R10MA
import benchmark as old_benchmark

get_benchmarks=types.FunctionType(old_benchmark.get_benchmarks.__code__,dict(old_benchmark.get_benchmarks.__globals__,ROOT=ROOT),'get_benchmarks')

class R10Env(R7Env):
    def __init__(self,kind='ma',stream_seed=None,variant='R10-B',shadow=True,**kwargs):
        self.variant_r10=variant;self.shadow=shadow;self.predictive_horizon=HORIZONS[kind]
        super().__init__(kind,stream_seed,profile=BASE_PROFILES[kind],**kwargs)
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs);e=self.env;self.benchmark,self.benchmark_cost=get_benchmarks(e)
        if self.variant_r10=='R9-A':
            e.controller.__class__=R9SA if e.kind=='sa' else R9MA;e.controller.initialize_r9('R9-A',self.predictive_horizon)
        elif self.variant_r10.startswith('R10'):
            e.controller.__class__=R10SA if e.kind=='sa' else R10MA;e.controller.initialize_r10(self.variant_r10,self.predictive_horizon)
        if e.folder:dump(e.folder/'benchmark_link.json',self.benchmark_cost)
        return obs,info
    def step(self,action):
        e=self.env
        if self.variant_r10.startswith('R10'):
            e.controller.r10_shadow_action=np.asarray(action).copy() if self.shadow else None
            if self.variant_r10=='R10-A':action=np.zeros_like(action)
        obs,r,term,trunc,info=super().step(action)
        if term or trunc:
            e.last_summary.update(r10_variant=self.variant_r10,predictive_horizon=self.predictive_horizon,benchmark_key=self.benchmark['key'],benchmark_cost=self.benchmark_cost)
            if e.folder:
                if self.variant_r10.startswith('R10'):
                    for name,rows in [('joint_candidates',e.controller.joint_rows),('ppo_shadow',e.controller.shadow_rows)]:
                        with gzip.open(e.folder/(name+'.jsonl.gz'),'wt',encoding='utf-8',compresslevel=1) as f:
                            for row in rows:f.write(json.dumps(clean(row),separators=(',',':'))+'\n')
                    with gzip.open(e.folder/'joint_predictions.json.gz','wt',encoding='utf-8',compresslevel=1) as f:json.dump(clean(e.controller.r10_predictions),f,separators=(',',':'))
                    pd.DataFrame(e.controller.maneuver_rows).to_csv(e.folder/'maneuvers.csv.gz',index=False);e.last_summary['r10_totals']=e.controller.r10_totals
                elif self.variant_r10=='R9-A':
                    with gzip.open(e.folder/'coordination.jsonl.gz','wt',encoding='utf-8',compresslevel=1) as f:
                        for row in e.controller.coordination_rows:f.write(json.dumps(clean(row),separators=(',',':'))+'\n')
                    pd.DataFrame(e.controller.schedule_rows).to_csv(e.folder/'speed_schedules.csv.gz',index=False)
                dump(e.folder/'summary.json',e.last_summary)
        return obs,r,term,trunc,info
