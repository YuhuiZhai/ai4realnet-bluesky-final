"""Isolated directional coordination study; completed experiments are read-only."""
from pathlib import Path
import os, sys, json, hashlib
OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parent
ROOT = WORKSPACE / 'bluesky-gym'
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
import numpy as np
# Reserved, never generated until a new directional-controller freeze.
BASE = dict(library='beam', global_value=True, alpha=1, traffic='ensemble', filter=True, beta=0., rho=1.)
METRICS = ['waypoint_reached','intrusion_events','intrusion_time','time_in_restricted_area','time_outside_sector','sector_exit_events','restricted_area_events','flight_time','total_reward']

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else x.item()), encoding='utf8')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

