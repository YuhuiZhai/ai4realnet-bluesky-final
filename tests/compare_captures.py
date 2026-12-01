"""Report parity without disguising wall-clock-dependent candidate-search differences."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
def compare(original,packaged,out):
    a=json.loads((original/'capture.json').read_text());b=json.loads((packaged/'capture.json').read_text())
    assert a['scene_sha256']==b['scene_sha256'] and a['model_sha256']==b['model_sha256']
    result={'scene_sha256':a['scene_sha256'],'model_sha256':a['model_sha256'],'original_complete':a['complete'],'packaged_complete':b['complete'],'checks':{}}
    for filename in ['saved_pool_inference.npz','prediction.npz','candidate_pools.npz']:
        x=np.load(original/filename);y=np.load(packaged/filename);checks={}
        for k in x:
            shape_equal=x[k].shape==y[k].shape
            checks[k]={'same_shape':shape_equal,'exact_equal':bool(shape_equal and np.array_equal(x[k],y[k],equal_nan=True))}
            if filename=='candidate_pools.npz':
                n=min(len(x[k]),len(y[k]));matches=np.all(x[k][:n]==y[k][:n],axis=tuple(range(1,x[k].ndim))) if x[k].ndim>1 else x[k][:n]==y[k][:n]
                checks[k].update(compared_decisions=n,equal_decisions=int(matches.sum()),initial_decision_equal=bool(matches[0]))
        result['checks'][filename]=checks
    result['native_metrics_equal']=a['metrics']==b['metrics'];result['native_metrics_original']=a['metrics'];result['native_metrics_packaged']=b['metrics']
    x=pd.read_csv(original/'native/episode_0000/trajectories.csv.gz');y=pd.read_csv(packaged/'native/episode_0000/trajectories.csv.gz')
    cols=[c for c in ['time','agent','lat','lon','heading','speed'] if c in x and c in y]
    result['native_trajectory_equal']=x[cols].equals(y[cols]);result['no_external_research_imports']=not(a['external_research_imports'] or b['external_research_imports'])
    x=pd.read_csv(original/'native/episode_0000/decisions.csv');y=pd.read_csv(packaged/'native/episode_0000/decisions.csv')
    result['native_commands_equal']=x[['time','agent','heading_command','speed_command']].equals(y[['time','agent','heading_command','speed_command']])
    result['fixed_input_math_and_inference_passed']=all(v['exact_equal'] for name,items in result['checks'].items() if name!='candidate_pools.npz' for v in items.values())
    result['full_execution_equal']=result['native_trajectory_equal'] and result['native_metrics_equal'] and result['native_commands_equal'] and all(v['exact_equal'] for v in result['checks']['candidate_pools.npz'].values())
    result['interpretation']='Exact fixed-input predictor/inference parity is required. Candidate search retains the original wall-clock guards; any execution differences are explicitly reported.'
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['checks','native_metrics_original','native_metrics_packaged']}))
    assert result['fixed_input_math_and_inference_passed'] and result['no_external_research_imports']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--packaged',type=Path,required=True);p.add_argument('--out',type=Path,required=True);compare(**vars(p.parse_args()))
