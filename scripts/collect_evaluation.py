"""Read completed native episodes without selecting outcomes or running policies."""
from pathlib import Path
import argparse,json,hashlib,datetime,sys,gzip,shutil
import numpy as np,pandas as pd
KEYS=['waypoint_reached','flight_time','intrusion_events','intrusion_time','restricted_area_events','time_in_restricted_area','sector_exit_events','time_outside_sector','total_reward']
PACKAGE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PACKAGE/'src/_frozen/bluesky-gym'))
from core.tools import kwikqdrdist
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
def collect(roots,manifest,out,cache):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    plan=json.loads(Path(manifest).read_text());policies=json.loads((PACKAGE/'configs/policies.json').read_text());allrows=[];sources=[];duplicates=[];latencies=[];issues=[];scenes=[];summaries=[]
    for kind in ['sa','ma']:
        choices={}
        for root in roots:
            base=Path(root)/kind;files=list(base.glob('block_*/completed_aircraft.csv'))
            if (base/'completed_aircraft.csv').exists():files.append(base/'completed_aircraft.csv')
            for f in sorted(files):
                try:data=pd.read_csv(f)
                except (pd.errors.EmptyDataError,PermissionError):continue
                for ep,g in data.groupby('episode_index'):
                    ep=int(ep);folder=f.parent/f'native/episode_{ep:04d}';sfile=folder/'summary.json'
                    if len(g)!= (1 if kind=='sa' else 10):issues.append(dict(kind=kind,episode=ep,reason='incomplete_aircraft_group',path=str(f)));continue
                    if not sfile.exists() or not (folder/'trajectories.csv.gz').exists():issues.append(dict(kind=kind,episode=ep,reason='missing_summary_or_trace',path=str(f)));continue
                    s=json.loads(sfile.read_text());expected=plan[kind][str(ep)]['sha256'];assert s['scene_sha256']==expected and (g.scene_sha256==expected).all(),(kind,ep,'scene mismatch')
                    if s.get('model_sha256'):assert s['model_sha256']==policies[kind]['sha256']
                    for _,row in g.iterrows():
                        for k in KEYS:assert np.isclose(float(row[k]),s['aircraft_metrics'][row.agent][k]),(kind,ep,row.agent,k)
                    # Input roots are chronological. Keep the first complete run,
                    # independent of its outcome, and explicitly list repeats.
                    if ep in choices:duplicates.append(dict(kind=kind,episode=ep,retained=str(choices[ep][0]),duplicate=str(folder)));continue
                    choices[ep]=(folder,s)
        for ep,(folder,s) in sorted(choices.items()):
            token=hashlib.sha256(str(folder).encode()).hexdigest();cached=cache/(token+'.json')
            if cached.exists():entry=json.loads(cached.read_text())
            else:
                trace=pd.read_csv(folder/'trajectories.csv.gz',usecols=['agent','time','lat','lon']);bp=folder/'r27_benchmark.json'
                if not bp.exists():bp=PACKAGE/'src/_frozen'/('r28_sa_validation' if kind=='sa' else 'r26_extended_final')/'benchmarks'/(s['benchmark_key']+'.json')
                b=json.loads(bp.read_text());assert b['signature']['scene_sha256']==s['scene_sha256'];rows=[]
                for a,m in s['aircraft_metrics'].items():
                    t=trace[trace.agent==a].sort_values('time');times=t.time.to_numpy();assert times[0]==0 and times[-1]==m['flight_time'] and np.all(np.diff(times)==1),(kind,ep,a,'native clock')
                    ll=t[['lat','lon']].to_numpy();length=float((kwikqdrdist(ll[:-1,0],ll[:-1,1],ll[1:,0],ll[1:,1])[1]*1852).sum());ref=b['aircraft'][a];rt=m['flight_time']/ref['reference_travel_time_s'] if ref['reference_travel_time_s'] else np.nan;rd=length/ref['feasible_shortest_path_distance_m'] if ref['feasible_shortest_path_distance_m'] else np.nan
                    rows.append(dict(kind=kind,episode=ep,agent=a,scene_sha256=s['scene_sha256'],model_sha256=policies[kind]['sha256'],**{k:m[k] for k in KEYS},safe_arrival=int(m['waypoint_reached'] and not any(m[k] for k in ['intrusion_time','time_in_restricted_area','time_outside_sector'])),timeout=int(not m['waypoint_reached'] and m['flight_time']>=3000),failed=int(not m['waypoint_reached'] and m['flight_time']<3000),actual_travel_distance_m=length,travel_time_ratio=rt,distance_detour_ratio=rd,speed_time_factor=rt/rd if rd>0 else np.nan,relative_travel_delay_pct=100*(rt-1),excess_travel_time_s=m['flight_time']-ref['reference_travel_time_s'] if ref['reference_travel_time_s'] else np.nan,benchmark_key=b['key'],benchmark_valid=ref['benchmark_valid'],benchmark_status=ref['status'],**{k:ref[k] for k in ['direct_euclidean_od_distance_m','feasible_shortest_path_distance_m','reference_travel_time_s','nominal_speed_reference_time_s']}))
                entry=dict(rows=rows,source=dict(kind=kind,episode=ep,scene_sha256=s['scene_sha256'],folder=str(folder),native_trace_sha256=sha(folder/'trajectories.csv.gz'),summary_sha256=sha(folder/'summary.json'),benchmark_sha256=sha(bp),model_sha256=policies[kind]['sha256'],completion_evidence='complete aircraft CSV reconciled with native summary and continuous 1-second trace',scene=json.loads((folder/'scene.json').read_text())['scene']),latencies=pd.read_csv(folder/'latencies.csv').seconds.tolist(),benchmark=b);dump(cached,entry)
            allrows.extend(entry['rows']);source=dict(entry['source']);source['summary_sha256']=sha(folder/'summary.json');scenes.append(dict(kind=kind,episode=ep,sha256=source['scene_sha256'],scene=source.pop('scene')));sources.append(source);latencies.extend(dict(kind=kind,episode=ep,seconds=x) for x in entry['latencies']);dump(out/'benchmarks'/(entry['benchmark']['key']+'.json'),entry['benchmark'])
        missing=sorted(set(range(len(plan[kind])))-set(choices));prefix=next((i for i in range(len(plan[kind])) if i not in choices),len(plan[kind]));summaries.append(dict(kind=kind,requested_scenarios=len(plan[kind]),completed_scenarios=len(choices),completed_prefix=prefix,complete=len(choices)==len(plan[kind]),missing_episodes=missing,completed_episodes=sorted(choices)))
    df=pd.DataFrame(allrows);lat=pd.DataFrame(latencies);stats=[]
    for kind,g in df.groupby('kind'):
        g.to_csv(out/f'{kind}_official_aircraft.csv',index=False);l=lat[lat.kind==kind];l.to_csv(out/f'{kind}_decision_latencies.csv.gz',index=False)
        r=dict(kind=kind,scenarios=g.episode.nunique(),controlled_aircraft=len(g),arrivals=int(g.waypoint_reached.sum()),safe_arrivals=int(g.safe_arrival.sum()),arrival_rate=g.waypoint_reached.mean(),safe_arrival_rate=g.safe_arrival.mean(),timeouts=int(g.timeout.sum()),failures=int(g.failed.sum()),invalid_references=int((~g.benchmark_valid).sum()),decisions=len(l),mean_decision_s=l.seconds.mean(),P99_decision_s=l.seconds.quantile(.99),max_decision_s=l.seconds.max(),decisions_over2=int((l.seconds>2).sum()))
        for k in KEYS:r[k+'_total']=g[k].sum();r[k+'_mean']=g[k].mean()
        for name,col in [('RT','travel_time_ratio'),('RD','distance_detour_ratio'),('RV','speed_time_factor')]:
            r[name+'_valid_n']=int(g[col].notna().sum());r['mean_'+name]=g[col].mean();r['median_'+name]=g[col].median();r['P90_'+name]=g[col].quantile(.9);r['P95_'+name]=g[col].quantile(.95)
        stats.append(r)
        g.groupby('episode').agg(aircraft=('agent','size'),arrival_rate=('waypoint_reached','mean'),safe_arrival_rate=('safe_arrival','mean'),timeouts=('timeout','sum'),mean_travel_time_ratio=('travel_time_ratio','mean'),mean_distance_detour_ratio=('distance_detour_ratio','mean'),mean_relative_delay_pct=('relative_travel_delay_pct','mean')).reset_index().to_csv(out/f'{kind}_scenario_metrics.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'summary.csv',index=False)
    for name,items in [('scene_provenance',sources),('completed_scenes',scenes)]:
        with gzip.open(out/(name+'.jsonl.gz'),'wt',encoding='utf-8') as f:
            for item in items:f.write(json.dumps(item)+'\n')
    result=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),coverage=summaries,summary=stats,duplicates=duplicates,incomplete_artifact_groups=issues,scenario_protocol='One seed42 generator stream per track; contiguous shards resume its saved pre-scenario RNG state. Only global episode zero has native reset seed42. Every physical scene hash is checked.',completion_protocol='Only full completed scenarios; all aircraft and failures retained. Operationally unfinished scenarios are missing coverage, not physical timeouts. First complete duplicate retained regardless of outcome.')
    result['budget_incomplete_attempts']=[]
    result['operational_failures']=[]
    for root in roots:
        for p in Path(root).glob('*/*/run_result.json'):
            run=json.loads(p.read_text())
            if run.get('budget_stopped'):result['budget_incomplete_attempts'].extend(dict(kind=run['kind'],**v,run_result=str(p)) for v in run['partial'])
            if run.get('operational_failure'):result['operational_failures'].append(dict(kind=run['kind'],run_result=str(p),failure=run['operational_failure'],partial=run['partial']))
        for p in Path(root).glob('*/*/process_result.json'):
            process=json.loads(p.read_text())
            if process.get('returncode'):result['operational_failures'].append(dict(process_result=str(p),**process))
    dump(out/'coverage.json',result);print(pd.DataFrame(stats)[['kind','scenarios','arrivals','safe_arrivals','timeouts','mean_RT','mean_decision_s']].to_string(index=False));print('prefixes',[(x['kind'],x['completed_prefix']) for x in summaries],'duplicates',len(duplicates),'artifact issues',len(issues),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--cache',required=True);collect(**vars(p.parse_args()))
