"""Isolated R17, with one immutable 120-minute experiment window."""
from pathlib import Path
import sys,os,json,datetime,hashlib,time
sys.dont_write_bytecode=True
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R16=WORKSPACE/'r16_hard_navigation'
sys.path.insert(0,str(R16));import r16_boot
from r16_boot import clean,sha,BASE_PROFILES,HORIZONS,VALIDATION_SEEDS,R10,R15
sys.path.insert(0,str(ROOT))
START='2026-11-29T23:01:18+00:00';DEADLINE='2026-11-30T01:01:18+00:00';LAUNCH_STOP='2026-11-30T00:41:18+00:00';EXPERIMENT_STOP='2026-11-30T00:46:18+00:00'
FRESH={'ma':70177102,'sa':70177101};VARIANTS=['R10-A','R16-A','R16-B','R17-A','R17-B','R17-C']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def expired(stop=EXPERIMENT_STOP):return datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(stop)
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False),encoding='utf-8')
    for _ in range(50):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.02)
    if path.name.endswith('_progress.json'):return
    tmp.replace(path)
