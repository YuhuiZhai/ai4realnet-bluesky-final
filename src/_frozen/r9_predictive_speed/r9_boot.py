"""Isolated R9 experiment; archived implementations and outputs are read-only."""
from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;WORKSPACE=ROOT.parent
R8=WORKSPACE/'r8_shortest_path';SPEED=WORKSPACE/'r8_speed_diagnostics'
sys.path.insert(0,str(R8));import r8_boot
from r8_boot import dump,sha,clean,MODELS,VALIDATION_SEEDS,BASE_PROFILES
sys.path.insert(0,str(ROOT))
START_UTC='2026-11-28T21:21:22+00:00'
DEADLINE_UTC='2026-11-28T22:51:22+00:00'
LAUNCH_CUTOFF_UTC='2026-11-28T22:41:22+00:00'
FRESH_SEEDS={'sa':65922001,'ma':65922002}
