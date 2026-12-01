"""Isolated R18 and immutable 90-minute execution window."""
from pathlib import Path
import sys,os,json,datetime,hashlib,time
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R17=WORKSPACE/'r17_dynamic_coordination'
sys.path.insert(0,str(R17));import r17_boot
from r17_boot import clean,sha,BASE_PROFILES,HORIZONS,VALIDATION_SEEDS,R10,R15,R16
sys.path.insert(0,str(ROOT))
START='2026-11-30T02:13:07+00:00';DEADLINE='2026-11-30T03:43:07+00:00';LAUNCH_STOP='2026-11-30T03:23:07+00:00';EXPERIMENT_STOP='2026-11-30T03:28:07+00:00'
FRESH={'ma':70188102,'sa':70188101};VARIANTS=['R16-B','R18-A','R18-B','R18-C','R18-D']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def expired(stop=EXPERIMENT_STOP):return datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(stop)
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False),encoding='utf-8')
    for _ in range(50):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.02)
    if path.name.endswith('_progress.json'):return
    tmp.replace(path)
