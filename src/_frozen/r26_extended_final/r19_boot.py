"""R19 isolation and immutable two-hour execution window."""
from pathlib import Path
import sys,os,json,datetime,time,hashlib
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R18=WORKSPACE/'r18_augmented_coordination'
sys.path.insert(0,str(R18));import r18_boot
from r18_boot import clean,sha,VALIDATION_SEEDS,R10,R15,R16,BASE_PROFILES,HORIZONS
sys.path.insert(0,str(ROOT))
START='2026-11-30T23:21:00+00:00';TRAIN_STOP='2026-12-01T01:16:00+00:00';LAUNCH_STOP='2026-12-01T02:04:00+00:00';EVALUATION_STOP='2026-12-01T02:10:00+00:00';DEADLINE='2026-12-01T02:21:00+00:00'
TRAIN_STREAM=86126001;FRESH_STREAM=87126001;POLICY_SEED=1901;K=8;MAX_AIRCRAFT=16
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def expired(stop=DEADLINE):return datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(stop)
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)

