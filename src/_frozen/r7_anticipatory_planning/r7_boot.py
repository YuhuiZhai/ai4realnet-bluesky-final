from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R6=WORKSPACE/'r6_safety_first'
sys.path.insert(0,str(R6));import r6_boot
from r6_boot import R51,R52,dump,sha,clean,append,provenance,VALIDATION_SEEDS
sys.path.insert(0,str(ROOT))
START_UTC='2026-11-28T06:06:07+00:00'
DEADLINE_UTC='2026-11-28T07:06:07+00:00'
