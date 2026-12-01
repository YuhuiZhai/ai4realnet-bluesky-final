"""R8 is isolated; all prior controllers and checkpoints remain read-only."""
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
R7 = WORKSPACE / 'r7_anticipatory_planning'
sys.path.insert(0, str(R7))
import r7_boot
from r7_boot import R6, R51, dump, clean, sha, VALIDATION_SEEDS, provenance
sys.path.insert(0, str(ROOT))
START_UTC = '2026-11-28T17:59:30+00:00'
DEADLINE_UTC = '2026-11-28T19:29:30+00:00'
LAUNCH_CUTOFF_UTC = '2026-11-28T19:19:30+00:00'
MODELS = {}  # No earlier policy weights are distributed.
BASE_PROFILES = {'sa': 'MultiStage', 'ma': 'Boundary'}
FRESH_SEEDS = {'sa': 65812001, 'ma': 65812002}
