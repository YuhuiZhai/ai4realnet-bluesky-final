"""Capture matched native execution for source/package parity. No optimization."""
from pathlib import Path
import argparse,json,os,sys,hashlib,time
p=argparse.ArgumentParser();p.add_argument('--kind',choices=['sa','ma'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--original-runtime',type=Path);p.add_argument('--max-steps',type=int,default=10000);a=p.parse_args()
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
a.out.mkdir(parents=True,exist_ok=True);os.environ['AIRSPACE_CACHE']=str(a.out/'.cache/benchmarks')
if a.original_runtime:
    runtime=a.original_runtime.resolve();sys.path.insert(0,str(runtime/('r28_sa_validation' if a.kind=='sa' else 'r26_extended_final')))
    if a.kind=='sa':import r27_boot
    else:import r19_boot
else:
    from src.policy import bootstrap,RUNTIME
    bootstrap(a.kind);runtime=RUNTIME
from src.policy import initialize_simulator
initialize_simulator()
if a.kind=='sa':
    from environment_r27 import CandidateEnv,get_benchmarks
    from policy_r27 import load_policy,tensors,batch
else:
    from environment_r19 import CandidateEnv,get_benchmarks
    from policy_r19 import load_policy,tensors,batch
if a.original_runtime:
    # Only relocate cache I/O for Windows MAX_PATH; original numerical code is untouched.
    cache_root=a.out.parent/'b';(cache_root/'benchmarks').mkdir(parents=True,exist_ok=True)
    get_benchmarks.__globals__['ROOT']=cache_root
import numpy as np
import prediction_r18 as prediction
cfg=json.loads((ROOT/'configs/policies.json').read_text())[a.kind];model,_=load_policy(ROOT/cfg['model'])
env=CandidateEnv(42,record_dir=a.out/'native',tag='parity-'+a.kind,panel='canonical');obs,_=env.reset(seed=42)
fixture=np.load(ROOT/f'tests/fixtures/{a.kind}_candidate_observations.npz');saved={k:fixture[k][:20] for k in ['global_state','candidates','mask','prior']};inference=model.act(tensors(saved),True)
np.savez_compressed(a.out/'saved_pool_inference.npz',**{k:v.numpy() for k,v in inference.items()})
state=env.env.state;ids=state['ids'][:1] if a.kind=='sa' else state['ids'];goals=np.array([env.env.controller.goals[x] for x in ids]);u=np.column_stack([np.linspace(-.6,.6,len(ids)),np.linspace(.4,-.4,len(ids))])
pred=prediction.interval(state['p'][:len(ids)],state['h'][:len(ids)],state['v'][:len(ids)],u,goal=goals)
def arrays(x,prefix='x'):
    result={}
    if isinstance(x,dict):
        for k,v in x.items():result.update(arrays(v,prefix+'_'+str(k)))
    elif isinstance(x,(tuple,list)):
        for i,v in enumerate(x):result.update(arrays(v,prefix+'_'+str(i)))
    elif isinstance(x,(np.ndarray,int,float,bool,np.generic)):result[prefix]=np.asarray(x)
    return result
np.savez_compressed(a.out/'prediction.npz',**arrays(pred))
observations=[];actions=[];done=False;steps=0;started=time.perf_counter()
while not done and steps<a.max_steps:
    observations.append({k:v.copy() for k,v in obs.items()});r=model.act(tensors(batch([obs])),True);slot=int(r['actions'][0]) if obs['mask'].any() else -1;actions.append(slot)
    meta=dict(learned=True,residual_logits=r['residual'][0].numpy(),deterministic_logits=r['prior'][0].numpy(),probabilities=r['probabilities'][0].numpy(),policy_entropy=float(r['entropy'][0]))
    obs,_,term,trunc,info=env.step(slot,0.,meta);done=term or trunc;steps+=1
    if steps%25==0:print(json.dumps(dict(kind=a.kind,steps=steps,time=env.env.clock(),mode='original' if a.original_runtime else 'packaged')),flush=True)
summary=dict(complete=bool(done),steps=steps,scene_sha256=env.env.scene_sha,model_sha256=cfg['sha256'],metrics=env.env.final_infos,seconds=time.perf_counter()-started)
np.savez_compressed(a.out/'candidate_pools.npz',**{k:np.stack([o[k] for o in observations]) for k in observations[0]},actions=np.array(actions))
env.close()
files={name:str(Path(m.__file__).resolve()) for name,m in sys.modules.items() if getattr(m,'__file__',None) and Path(m.__file__).is_file()}
escaped=[name for name,path in files.items() if any(x in path for x in ['TUDelft_comp','chebyshev-ppo']) and not Path(path).is_relative_to(ROOT) and not Path(path).is_relative_to(runtime)]
summary['external_research_imports']=escaped;summary['runtime_modules']={name:str(Path(path).relative_to(runtime)).replace('\\','/') for name,path in files.items() if Path(path).is_relative_to(runtime)}
(a.out/'capture.json').write_text(json.dumps(summary,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)));assert not escaped,escaped
print(json.dumps({k:v for k,v in summary.items() if k not in ['metrics','runtime_modules']}),flush=True)
