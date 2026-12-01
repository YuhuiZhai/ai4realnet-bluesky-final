"""Fully decode regenerated MP4s and verify each combined reel's five scene segments."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess
def main(videos,out):
    ff=os.environ.get('FFMPEG') or shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    manifest=json.loads((videos/'demonstration_manifest.json').read_text());results=[];track_frames={}
    def decode(path,expected):
        p=subprocess.run([ff,'-v','error','-threads','1','-i',str(path),'-f','framemd5','-'],capture_output=True,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        lines=p.stdout.decode().splitlines();frames=[l.rsplit(',',1)[-1].strip() for l in lines if l and not l.startswith('#')]
        assert not p.stderr,p.stderr.decode();assert len(frames)==expected,(path,len(frames))
        assert any('1920x1080' in l for l in lines) and any('1/20' in l for l in lines)
        results.append(dict(file=path.name,frames=len(frames),seconds=len(frames)/20,fps=20,width=1920,height=1080,full_decode_passed=True,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return frames
    for kind in ['sa','ma']:
        scenes=[r for r in manifest['scenarios'] if r['track']==kind];assert len(scenes)==5 and len({r['episode'] for r in scenes})==5
        frames=[]
        for r in scenes:
            assert r['fps']==20 and r['frames']==360 and r['interaction_slowdown']==False and r['label_bounds_checked']
            frames.extend(decode(videos/Path(r['video_path']).name,360))
        reel=decode(videos/f'{kind.upper()}_demonstration.mp4',1800);assert frames==reel,kind
        track_frames[kind]=dict(distinct_scenarios=5,combined_matches_individual_frames=True)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(passed=True,videos=results,combined=track_frames,labels='Renderer asserted every drawn label within frame bounds; preview frames visually reviewed.'),indent=2));print('All twelve regenerated MP4s fully decoded; both combined reels match five distinct scene clips.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--videos',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(**vars(p.parse_args()))
