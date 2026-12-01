from pathlib import Path
import sys,os,json,datetime,time,hashlib
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent
sys.path.insert(0,str(WORKSPACE/'r18_augmented_coordination'));import r18_boot
from r18_boot import clean,sha
sys.path.insert(0,str(ROOT))
START='2026-12-01T03:29:35+00:00';TRAIN_STOP=START;EVALUATION_STOP='2026-12-01T03:54:30+00:00';DEADLINE='2026-12-01T03:59:35+00:00'
TRAIN_STREAM=92701001;VALID_STREAM=92702001;FRESH_STREAM=92812001;POLICY_SEED=2701;K=8
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def expired(stop=DEADLINE):return datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(stop)
def dump(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False))
    for _ in range(50):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.02)
    if path.name.endswith('status.json') or path.name=='progress.json':return
    tmp.replace(path)
