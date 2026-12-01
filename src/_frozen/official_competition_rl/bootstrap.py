"""Pin official simulator imports before loading read-only legacy controllers."""
from pathlib import Path
import os,sys,json,hashlib,importlib,subprocess
OUT=Path(__file__).resolve().parent
WORKSPACE=OUT.parent
REPO=WORKSPACE/'bluesky-gym'
LEGACY=WORKSPACE/'hierarchical_rl_experiment'
PREVIOUS=WORKSPACE/'rl_control_extension'
sys.dont_write_bytecode=True
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[name]='1'
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
sys.path.insert(0,str(REPO))
OFFICIAL_MODULES=['core.scenario','core.tools','core.actions','core.observations','bluesky_gym.envs.competition_env','bluesky_zoo.competition.competition']
for name in OFFICIAL_MODULES:
    module=importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(REPO),(name,module.__file__)
sys.path.insert(0,str(LEGACY))
import common
common.ROOT=REPO
sys.path.insert(0,str(PREVIOUS))
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(OUT))
from calibrated_predictor import install_for_configuration,LABEL
install_for_configuration({'predictor':LABEL})
import numpy as np

CHECKPOINTS=[10240,25600,51200,102400,250112,500224,1000192]
VALIDATION_SEED={'sa':61002001,'ma':61002002}
TRAIN_SEEDS={'sa':{31:61001031,32:61001032,33:61001033},'ma':{31:61011031,32:61011032,33:61011033}}
METRICS=['waypoint_reached','intrusion_events','intrusion_time','restricted_area_events','time_in_restricted_area','sector_exit_events','time_outside_sector','flight_time','total_reward']

def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    if isinstance(x,Path):return str(x)
    return x
def dump(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(clean(x),indent=2,allow_nan=False),encoding='utf8');temp.replace(path)
def append(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(clean(x),allow_nan=False)+'\n')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def provenance():
    return dict(branch='AI4REAL-NET-Competition',commit='00930013219af4c17e509c3efc84a8becd0f3546',
                modules={n:dict(path=str(Path(importlib.import_module(n).__file__).resolve().relative_to(WORKSPACE)),sha256=sha(importlib.import_module(n).__file__)) for n in OFFICIAL_MODULES},python=sys.version)
