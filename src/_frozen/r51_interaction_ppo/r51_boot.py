"""Read-only imports of R4 and the pinned official environment."""
from pathlib import Path
import sys, os, json, time
ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(WORKSPACE / 'official_competition_rl'))
import bootstrap
from bootstrap import clean, sha, provenance, append
from robust_io import dump
sys.path.insert(0, str(ROOT))
START_UTC = '2026-11-28T02:56:53+00:00'
DEADLINE_UTC = '2026-11-28T03:56:53+00:00'
VALIDATION_SEEDS = {'sa': 65102001, 'ma': 65102002}
TRAIN_STREAM = {'sa': 65110000, 'ma': 65120000}
CHECKPOINTS = [10240, 25600, 51200]

