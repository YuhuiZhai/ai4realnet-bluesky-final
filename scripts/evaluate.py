"""Resumable official-generator evaluation; completed adverse outcomes are never filtered."""
from pathlib import Path
import argparse, concurrent.futures, copy, json, os, subprocess, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def make_plan(kind, panel, count, path):
    from src.policy import bootstrap, initialize_simulator
    bootstrap(kind)
    initialize_simulator()
    from environment import OfficialEnergyEnv, scene_fingerprint
    from gymnasium.utils import seeding
    seed = 42 if panel == 'canonical' else (92812001 if kind == 'sa' else 87126001)
    if panel == 'canonical':
        plan = json.loads((ROOT/'configs/canonical_stream_manifest.json').read_text())
        if count > len(plan[kind]): raise ValueError('Canonical manifest contains 1,000 scenarios.')
    else:
        env=OfficialEnergyEnv(kind,seed);rng,_=seeding.np_random(seed);plan={'sa':{},'ma':{}}
        try:
            for i in range(count):
                state=copy.deepcopy(rng.bit_generator.state)
                scene=env.base.scenario_generator.generate(rng)
                plan[kind][str(i)]={'sha256':scene_fingerprint(scene),'rng_state':state}
        finally:env.close()
    path.write_text(json.dumps(plan))
    return seed,plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind',choices=['sa','ma'],required=True)
    p.add_argument('--panel',choices=['canonical','research'],default='canonical')
    p.add_argument('--episodes',type=int)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--block-size',type=int,default=10)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();count=a.episodes if a.episodes is not None else (1000 if a.panel=='canonical' else 100)
    if min(count,a.workers,a.block_size)<1:p.error('Counts must be positive')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    identity={'kind':a.kind,'panel':a.panel,'seed':42 if a.panel=='canonical' else (92812001 if a.kind=='sa' else 87126001),'model':json.loads((ROOT/'configs/policies.json').read_text())[a.kind]}
    ident=out/'evaluation_identity.json'
    if ident.exists():
        if not a.resume:p.error('Output exists; use --resume to preserve and continue completed records.')
        if json.loads(ident.read_text())!=identity:raise ValueError('Output belongs to a different policy or RNG stream')
    ident.write_text(json.dumps(identity,indent=2));manifest=out/'stream_manifest.json'
    # Regeneration is deterministic and contains RNG states, not simulated trajectories.
    seed,plan=make_plan(a.kind,a.panel,max(count,100 if a.panel=='research' else count),manifest)
    completed=set()
    for f in (out/a.kind).glob('block_*/native/episode_*/summary.json'):
        s=json.loads(f.read_text());ep=s.get('canonical_episode')
        if ep is not None and s.get('model_sha256')==identity['model']['sha256'] and s['scene_sha256']==plan[a.kind][str(ep)]['sha256']:
            if len(s['aircraft_metrics'])==(1 if a.kind=='sa' else 10):completed.add(ep)
    missing=[i for i in range(count) if i not in completed];blocks=[]
    for i in missing:
        if blocks and i==blocks[-1][-1]+1 and len(blocks[-1])<a.block_size:blocks[-1].append(i)
        else:blocks.append([i])
    def run(block):
        name=f'block_{block[0]:04d}_{time.time_ns()}';target=out/a.kind/name;target.mkdir(parents=True)
        command=[sys.executable,str(ROOT/'scripts/_evaluate_worker.py'),'--kind',a.kind,'--episodes',str(len(block)),'--out',str(target),'--start',str(block[0]),'--canonical-manifest',str(manifest),'--seed',str(seed),'--panel',a.panel]
        env=dict(os.environ,AIRSPACE_CACHE=str(out/'.cache/benchmarks'),PYTHONDONTWRITEBYTECODE='1')
        with (target/'worker.log').open('w') as log:
            r=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)|getattr(subprocess,'CREATE_NO_WINDOW',0))
        result={'start':block[0],'requested':len(block),'returncode':r.returncode,'directory':str(target.relative_to(out))}
        (target/'process_result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return r.returncode
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:codes=list(pool.map(run,blocks))
    summary={'requested':count,'already_complete':len(completed&set(range(count))),'blocks_launched':len(blocks),'failed_processes':sum(c!=0 for c in codes),'workers':a.workers,'panel':a.panel}
    (out/'launcher_result.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    if any(codes):raise SystemExit('Some blocks failed. Attempts are preserved; inspect worker.log and use --resume.')

if __name__=='__main__':main()
