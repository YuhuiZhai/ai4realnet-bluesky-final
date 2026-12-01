import r15_boot
from r15_boot import *
import types,copy,gzip
from environment_r10 import R10Env
from controller_r10 import R10SA,R10MA,R10Mixin
import benchmark
get_benchmarks=types.FunctionType(benchmark.get_benchmarks.__code__,dict(benchmark.get_benchmarks.__globals__,ROOT=ROOT),'get_benchmarks')
reset_cached=types.FunctionType(R10Env.reset.__code__,dict(R10Env.reset.__globals__,get_benchmarks=get_benchmarks),argdefs=R10Env.reset.__defaults__,closure=R10Env.reset.__closure__)
class AuditMixin:
    def finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit):
        result=R10Mixin.finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit)
        self.r15_predictions.append(dict(time=state['time'],plans=copy.deepcopy(chosen),audit=copy.deepcopy(detail['audit']),state={k:copy.deepcopy(state[k]) for k in ['ids','p','h','v','velocity']},truncated=truncated,cap_hit=cap_hit,runtime_fallback=not bool(candidates)))
        return result
class AuditSA(AuditMixin,R10SA):pass
class AuditMA(AuditMixin,R10MA):pass
class R15Env(R10Env):
    def __init__(self,*args,variant='R10-A',buffer=0.,**kwargs):
        self.variant_r15=variant;self.buffer_r15=buffer;super().__init__(*args,variant='R10-C',shadow=False,**kwargs)
    def reset(self,**kwargs):
        obs,info=reset_cached(self,**kwargs);c=self.env.controller
        if self.variant_r15=='R10-A':c.__class__=AuditSA if c.single else AuditMA
        else:
            from controller_r15 import R15SA,R15MA
            c.__class__=R15SA if c.single else R15MA;c.initialize_r15(self.variant_r15,self.buffer_r15)
        c.r15_predictions=[];return obs,info
    def step(self,action):
        out=super().step(action)
        if out[2] or out[3]:
            e=self.env
            with gzip.open(e.folder/'r15_predictions.json.gz','wt',compresslevel=1) as f:json.dump(clean(e.controller.r15_predictions),f,separators=(',',':'))
        return out
