"""Frozen categorical policies through the unchanged official harness hooks.

Default invocation is strictly sequential seed42 evaluation. Optional contiguous
shards restore states from ONE canonical RNG stream; native resets after global
episode zero receive seed=None. Every physical scene fingerprint is checked.
"""
from pathlib import Path
import sys,os,json,time,argparse,datetime,hashlib,copy,csv,gzip
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
HERE=Path(__file__).resolve().parent;PACKAGE=HERE.parent
os.environ.setdefault('AIRSPACE_CACHE',str(PACKAGE/'.cache/benchmarks'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,default=str));tmp.replace(p)
class BudgetStop(Exception):pass

def main(kind,episodes=1000,out='evaluation',start=0,canonical_manifest=None,stop_utc=None,seed=42,panel='canonical'):
    sys.path.insert(0,str(PACKAGE))
    from src.policy import bootstrap,initialize_simulator
    bootstrap(kind);initialize_simulator()
    sys.path.insert(0,str(PACKAGE/'src/_frozen'/('r28_sa_validation' if kind=='sa' else 'r26_extended_final')))
    if kind=='sa':
        import r27_boot as boot
        from environment_r27 import CandidateEnv
        from policy_r27 import load_policy,tensors,batch
    else:
        import r19_boot as boot
        from environment_r19 import CandidateEnv
        from policy_r19 import load_policy,tensors,batch
    import numpy as np,pandas as pd,torch
    from scripts import evaluate_competition as official
    torch.set_num_threads(1);cfg=json.loads((PACKAGE/'configs/policies.json').read_text())[kind];modelpath=PACKAGE/cfg['model'];assert sha(modelpath)==cfg['sha256'];model,checkpoint=load_policy(modelpath);assert int(checkpoint['metadata']['steps'])==cfg['trained_transitions']
    output=Path(out).resolve();output.mkdir(parents=True,exist_ok=True);plan=json.loads(Path(canonical_manifest).read_text())[kind] if canonical_manifest else None
    if start:assert plan is not None
    holder={};started=time.perf_counter();observed=[];partial=[];all_latencies=[]
    class Harness:
        def __init__(self):
            self.adapter=CandidateEnv(seed,record_dir=output/'native',tag='SA-categorical' if kind=='sa' else 'MA-categorical',panel=panel);self.index=start-1;self.records=[];self.cached=None;self.completed=0;self.in_episode=False
            if start:
                e=self.adapter.env;e.base._np_random=np.random.default_rng();e.base._np_random.bit_generator.state=copy.deepcopy(plan[str(start)]['rng_state']);e.seeded=True;e.episode_index=start-1
        @property
        def agents(self):return self.adapter.env.base.agents
        def packet(self):return self.obs if kind=='sa' else {a:{'agent':a} for a in self.adapter.env.last_native_obs}
        def reset(self,seed=None,options=None):
            if stop_utc and utc()>=stop_utc:raise BudgetStop()
            self.index+=1;self.cached=None;self.latencies=[]
            # One seeded canonical reset; restored shards and following resets continue RNG.
            self.obs,info=self.adapter.reset(seed=seed if self.index==0 else None,options=options);self.in_episode=True
            e=self.adapter.env
            if plan:assert e.scene_sha==plan[str(self.index)]['sha256'],(kind,self.index,e.scene_sha)
            observed.append(dict(episode=self.index,sha256=e.scene_sha,native_reset_seed=seed if self.index==0 else None))
            dump(output/'progress.json',dict(utc=utc(),kind=kind,episode=self.index,completed=self.completed,native_time=0,model_sha256=cfg['sha256']))
            return self.packet(),info if kind=='sa' else e.last_native_info
        def act(self,obs):
            if self.cached is None:
                begun=time.perf_counter();result=model.act(tensors(batch([self.obs])),True);self.cached=int(result['actions'][0]) if self.obs['mask'].any() else -1;self.inference=time.perf_counter()-begun
                self.metadata=dict(learned=True,residual_logits=result['residual'][0].numpy(),deterministic_logits=result['prior'][0].numpy(),policy_entropy=float(result['entropy'][0]),probabilities=result['probabilities'][0].numpy())
            return self.cached
        def step(self,actions):
            if stop_utc and utc()>=stop_utc:raise BudgetStop()
            e=self.adapter.env;before={a:dict(m) for a,m in e.final_infos.items()}
            if kind=='ma':assert all(int(a)==self.cached for a in actions.values())
            self.obs,_,term,trunc,info=self.adapter.step(self.cached,self.inference,self.metadata);self.cached=None;self.latencies.append(float(info['selection']['decision_seconds']))
            if len(self.latencies)%25==0:dump(output/'progress.json',dict(utc=utc(),kind=kind,episode=self.index,completed=self.completed,native_time=e.clock(),model_sha256=cfg['sha256']))
            infos={a:dict(m) for a,m in e.last_native_info.items()};terms={a:bool(m['waypoint_reached']) for a,m in infos.items()};truncs={a:bool(e.clock()>=3000 and not terms[a]) for a in infos};rewards={a:m['total_reward']-before[a]['total_reward'] for a,m in infos.items()}
            for a,m in infos.items():
                if terms[a] or truncs[a]:self.records.append(dict(episode_index=self.index,agent=a,scene_sha256=e.scene_sha,**m))
            if term or trunc:
                self.completed+=1;self.in_episode=False;pd.DataFrame(self.records).to_csv(output/'completed_aircraft.csv',index=False);pd.DataFrame(dict(seconds=self.latencies)).to_csv(e.folder/'latencies.csv',index=False)
                # Native wrapper owns official summaries; tag identity only after completion.
                summary=e.last_summary;summary.update(canonical_episode=self.index,canonical_seed=seed,model_sha256=cfg['sha256'],finished_utc=utc(),panel=panel);dump(e.folder/'summary.json',summary);dump(e.folder/'r27_benchmark.json',e._r8_original_benchmark)
                all_latencies.extend(dict(episode=self.index,seconds=x) for x in self.latencies);pd.DataFrame(all_latencies).to_csv(output/'decision_latencies.csv',index=False)
            if kind=='sa':
                a=next(iter(infos));return self.obs,rewards[a],term,trunc,infos[a]
            return self.packet(),rewards,terms,truncs,infos
        def close(self):self.adapter.close()
    def make_env(requested,n_agents=10):
        assert requested==kind and n_agents==10;holder['env']=Harness();return holder['env']
    official.make_env=make_env;official.load_policy=lambda requested,model_path=None:lambda obs:holder['env'].act(obs)
    stopped=False;failure=None
    try:official.evaluate(kind,episodes,10,str(modelpath),str(output/'official_metrics.csv'))
    except BudgetStop:
        stopped=True;e=holder['env'].adapter.env;partial=[dict(episode=holder['env'].index,native_time=e.clock(),scene_sha256=e.scene_sha,metrics=e.final_infos)] if holder['env'].in_episode else [];dump(output/'unfinished.json',partial)
        if e.folder and partial:
            pd.DataFrame(e.trace).to_csv(e.folder/'partial_native_trace.csv.gz',index=False);dump(e.folder/'budget_incomplete.json',partial)
        holder['env'].close()
    except BaseException as error:
        import traceback
        failure=dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        if 'env' in holder:
            h=holder['env'];e=h.adapter.env
            partial=[dict(episode=h.index,native_time=e.clock(),scene_sha256=getattr(e,'scene_sha',None),metrics=e.final_infos)] if h.in_episode else []
            dump(output/'unfinished.json',partial)
            if e.folder and partial:pd.DataFrame(e.trace).to_csv(e.folder/'partial_native_trace.csv.gz',index=False)
            try:h.close()
            except Exception:pass
        dump(output/'failure.json',failure)
        if 'env' not in holder:raise
    # Imports and frozen source identities are recorded for package provenance.
    modules={}
    for name,mod in sys.modules.items():
        p=getattr(mod,'__file__',None)
        if p and Path(p).is_file() and Path(p).resolve().is_relative_to(PACKAGE/'src/_frozen'):modules[name]=str(Path(p).resolve().relative_to(PACKAGE/'src/_frozen'))
    dump(output/'run_result.json',dict(utc=utc(),kind=kind,start_episode=start,requested=episodes,completed=holder['env'].completed,partial=partial,budget_stopped=stopped,operational_failure=failure,elapsed_seconds=time.perf_counter()-started,model_sha256=cfg['sha256'],official_harness_sha256=sha(official.__file__),physical_scenes=observed,runtime_modules=modules))
    print(json.dumps(dict(kind=kind,start=start,completed=holder['env'].completed,budget_stopped=stopped)),flush=True)
    if failure:raise RuntimeError('Operational failure preserved in failure.json; scenario remains incomplete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['sa','ma'],required=True);p.add_argument('--episodes',type=int,default=1000);p.add_argument('--out',default='evaluation');p.add_argument('--start',type=int,default=0);p.add_argument('--canonical-manifest');p.add_argument('--stop-utc');p.add_argument('--seed',type=int,default=42);p.add_argument('--panel',default='canonical');main(**vars(p.parse_args()))
