"""Check frozen model identity, source provenance and complete repository payload hashes."""
from pathlib import Path
import argparse,ast,hashlib,json,re
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    models=json.loads((ROOT/'configs/policies.json').read_text())
    assert sorted(p.name for p in (ROOT/'models').iterdir())==['ma_policy.pt','sa_policy.pt']
    for kind,c in models.items():assert sha(ROOT/c['model'])==c['sha256'],kind
    sources=json.loads((ROOT/'provenance/source_manifest.json').read_text())
    for path,entry in sources.items():assert sha(ROOT/path)==entry['packaged_sha256'],path
    for path in ['src/_frozen/r28_sa_validation/controller_r27.py','src/_frozen/r28_sa_validation/policy_r27.py','src/_frozen/r26_extended_final/controller_r19.py','src/_frozen/r26_extended_final/policy_r19.py']:
        assert not sources[path]['changed'] and sources[path]['original_sha256']==sources[path]['packaged_sha256'],path
    for path,entry in sources.items():
        if '/bluesky-gym/' in path:assert not entry['changed'],path
    count=0
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        expected,path=line.split('  ',1);assert sha(ROOT/path)==expected,path;count+=1
    for p in ROOT.rglob('*.py'):
        if not any(x in p.relative_to(ROOT).parts for x in ['.venv','.git','.cache','outputs','training_runs']):ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    print(json.dumps(dict(passed=True,model_hashes={k:v['sha256'] for k,v in models.items()},source_files=len(sources),payload_files=count,official_sources_unchanged=True,selected_controller_and_scorer_sources_unchanged=True)))
if __name__=='__main__':main()
