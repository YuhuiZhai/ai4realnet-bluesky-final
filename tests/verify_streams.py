"""Check canonical and research scene identities using the unchanged official generator."""
from pathlib import Path
import argparse,copy,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main(kind,out):
    from src.policy import bootstrap,initialize_simulator
    bootstrap(kind);initialize_simulator()
    from environment import OfficialEnergyEnv,scene_fingerprint
    from gymnasium.utils import seeding
    import pandas as pd
    env=OfficialEnergyEnv(kind,42);results={}
    try:
        canonical=json.loads((ROOT/'configs/canonical_stream_manifest.json').read_text())[kind]
        research=pd.read_csv(ROOT/f'results/{kind}/research_official_aircraft.csv').groupby('episode').scene_sha256.first().to_dict()
        for panel,seed,expected in [('canonical',42,canonical),('research',92812001 if kind=='sa' else 87126001,research)]:
            rng,_=seeding.np_random(seed);states={}
            for i in range(len(expected)):
                state=copy.deepcopy(rng.bit_generator.state);scene=env.base.scenario_generator.generate(rng);actual=scene_fingerprint(scene)
                reference=expected[str(i)]['sha256'] if panel=='canonical' else expected[i]
                assert actual==reference,(kind,panel,i,actual,reference)
                if panel=='canonical':assert state==expected[str(i)]['rng_state']
                states[str(i)]={'sha256':actual,'rng_state':state}
            results[panel]={'seed':seed,'scenarios':len(states),'all_fingerprints_match':True}
            if panel=='research':
                out.parent.mkdir(parents=True,exist_ok=True);out.with_name(kind+'_research_stream.json').write_text(json.dumps(states))
    finally:env.close()
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps({'passed':True,'kind':kind,'panels':results},indent=2));print(json.dumps(results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['sa','ma'],required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
