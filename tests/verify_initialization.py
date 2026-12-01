"""Compare seeded from-scratch initialization with a historical initial checkpoint; no training."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main(kind,initial_checkpoint,out):
    from src.policy import bootstrap
    module=bootstrap(kind)
    import torch
    seed=2701 if kind=='sa' else 1901;torch.manual_seed(seed);fresh=module.CandidatePolicy();old,_=module.load_policy(initial_checkpoint)
    equal={k:torch.equal(v,old.state_dict()[k]) for k,v in fresh.state_dict().items()};assert all(equal.values()),equal
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(passed=True,kind=kind,seed=seed,tensors_compared=len(equal),exact_tensor_equality=True,original_initial_checkpoint_sha256=hashlib.sha256(initial_checkpoint.read_bytes()).hexdigest(),scope='Constructor only; no rollout, optimizer step or new saved checkpoint.'),indent=2));print(kind,'seeded initialization matches historical initial weights exactly')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['sa','ma'],required=True);p.add_argument('--initial-checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
