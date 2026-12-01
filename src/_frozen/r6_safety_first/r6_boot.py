from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
WORKSPACE=ROOT.parent
R52=WORKSPACE/'r52_minimal_geometric_ppo'
R51=WORKSPACE/'r51_interaction_ppo'
sys.dont_write_bytecode=True
sys.path.insert(0,str(R52))
import r52_boot
from r52_boot import dump,sha,clean,append,provenance,VALIDATION_SEEDS,TRAIN_STREAM
sys.path.insert(0,str(ROOT))
START_UTC='2026-11-28T05:02:47+00:00'
DEADLINE_UTC='2026-11-28T06:02:47+00:00'
