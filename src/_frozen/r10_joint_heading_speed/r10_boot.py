"""Isolated R10 experiment; original controllers, physics and checkpoints are read-only."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent;R9=WORKSPACE/'r9_predictive_speed'
sys.path.insert(0,str(R9));import r9_boot
from r9_boot import MODELS,VALIDATION_SEEDS,BASE_PROFILES,R8,SPEED,dump,sha,clean
sys.path.insert(0,str(ROOT))
START_UTC='2026-11-28T23:41:44+00:00'
DEADLINE_UTC='2026-11-29T01:11:44+00:00'
LAUNCH_CUTOFF_UTC='2026-11-29T01:01:44+00:00'
FRESH_SEEDS={'sa':66114101,'ma':66114102}
TRAIN_SEEDS={'sa':66114201,'ma':66114202}
HORIZONS={'sa':180,'ma':120}
CORE=['controller_r10.py','environment_r10.py','evaluate_r10.py','r10_boot.py']
