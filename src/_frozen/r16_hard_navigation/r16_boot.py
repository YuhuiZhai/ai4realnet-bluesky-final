"""Isolated, absolutely bounded R16 deterministic navigation experiment."""
from pathlib import Path
import sys,os,json,datetime,hashlib
sys.dont_write_bytecode=True
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R15=WORKSPACE/'r15_geometry_authority';R10=WORKSPACE/'r10_joint_heading_speed';R11=WORKSPACE/'r11_parameter_authority';R12=WORKSPACE/'r12_stochastic_priority'
sys.path.insert(0,str(R15));import r15_boot
from r15_boot import clean,sha,BASE_PROFILES,HORIZONS,VALIDATION_SEEDS
sys.path.insert(0,str(ROOT))
START='2026-11-29T20:44:27+00:00';DEADLINE='2026-11-29T22:14:27+00:00';EXPERIMENT_STOP='2026-11-29T22:03:27+00:00';LAUNCH_STOP='2026-11-29T21:58:27+00:00'
FRESH={'ma':70166102,'sa':70166101};VARIANTS=['R10-A','R15-C500','R16-A','R16-B','R16-C']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def expired(stop=EXPERIMENT_STOP):return datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(stop)
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
