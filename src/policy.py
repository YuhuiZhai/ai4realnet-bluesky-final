"""Load either frozen policy without a dependency on the research workspace."""
from pathlib import Path
import hashlib, importlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'src' / '_frozen'
_track = None

def bootstrap(kind):
    global _track
    if kind not in ('sa', 'ma'):
        raise ValueError(kind)
    if _track is not None and kind != _track:
        raise RuntimeError('Use a separate process for each track: BlueSky has global state.')
    _track = kind
    sys.dont_write_bytecode = True
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ.setdefault('AIRSPACE_CACHE', str(ROOT / '.cache' / 'benchmarks'))
    sys.path.insert(0, str(RUNTIME / ('r28_sa_validation' if kind == 'sa' else 'r26_extended_final')))
    importlib.import_module('r27_boot' if kind == 'sa' else 'r19_boot')
    return importlib.import_module('policy_r27' if kind == 'sa' else 'policy_r19')

def initialize_simulator():
    """Use pinned settings and a private writable cache, never ~/bluesky settings."""
    import bluesky as bs
    if bs.sim is None:
        work = Path(os.environ['AIRSPACE_CACHE']).resolve().parent / ('bluesky_' + str(os.getpid()))
        work.mkdir(parents=True, exist_ok=True)
        bs.init(mode='sim', detached=True, workdir=work, configfile=str(ROOT/'configs/bluesky.cfg'))

def load(kind):
    module = bootstrap(kind)
    config = json.loads((ROOT / 'configs' / 'policies.json').read_text())[kind]
    path = ROOT / config['model']
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != config['sha256']:
        raise ValueError(f'{kind}: checkpoint hash mismatch')
    model, checkpoint = module.load_policy(path)
    assert checkpoint['metadata']['steps'] == config['trained_transitions']
    return model, checkpoint, module

def environment(kind, **kwargs):
    bootstrap(kind)
    initialize_simulator()
    module = importlib.import_module('environment_r27' if kind == 'sa' else 'environment_r19')
    return module.CandidateEnv(**kwargs)
