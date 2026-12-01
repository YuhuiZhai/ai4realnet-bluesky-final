from pathlib import Path
import sys,json,os
ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent
ARCHIVE=WORKSPACE/'r51_interaction_ppo'
sys.dont_write_bytecode=True
sys.path.insert(0,str(ARCHIVE))
import r51_boot
from r51_boot import dump,sha,clean,append,provenance,TRAIN_STREAM,VALIDATION_SEEDS
sys.path.insert(0,str(ROOT))
START_UTC='2026-11-28T03:58:42+00:00'
DEADLINE_UTC='2026-11-28T04:58:42+00:00'
CHECKPOINTS=[10240,25600]

