"""Render frozen saved native trajectories only; never imports a controller."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import json,hashlib,subprocess,math,shutil,textwrap,ctypes,sys,re
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
from shapely.geometry import Point,Polygon
D=Path(__file__).resolve().parent.parent;W=D.parent;V=D/'videos';A=D/'examples/demonstrations';Q=D/'render_work/demonstrations'
V.mkdir(exist_ok=True);A.mkdir(exist_ok=True);Q.mkdir(parents=True,exist_ok=True)
if os.name=='nt':
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.kernel32.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
ffmpeg_path=os.environ.get('FFMPEG') or shutil.which('ffmpeg')
if not ffmpeg_path:
    import imageio_ffmpeg
    ffmpeg_path=imageio_ffmpeg.get_ffmpeg_exe()
FF=Path(ffmpeg_path)
from matplotlib import font_manager
FONT=font_manager.findfont('DejaVu Sans')
FONT_BOLD=font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold'))
CFG=json.loads((D/'configs/policies.json').read_text());SCREEN=json.loads((A/'selection.json').read_text())
WIDTH,HEIGHT,FPS=1920,1080,20
PREVIEW_ONLY='--preview-only' in sys.argv
INK='#15283f';MUTED='#53667b';BG='#f4f7fb';GRAY='#909ba8'
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#8067b4','#8c6537','#269ca8','#bc8b00','#5661c6','#b23b59']
fonts={n:ImageFont.truetype(FONT,n) for n in [18,20,22,24,26,28,30,32,40,48]}
bold={n:ImageFont.truetype(FONT_BOLD,n) for n in [22,24,26,28,30,32,40,48]}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):Path(p).write_text(json.dumps(o,indent=2),encoding='utf-8')
def run(args):return subprocess.run([str(FF),*args],check=True,capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def txt(draw,xy,text,size=24,fill=INK,strong=False):
    f=(bold if strong and size in bold else fonts)[size];bb=draw.textbbox(xy,text,font=f)
    assert bb[0]>=0 and bb[1]>=0 and bb[2]<WIDTH and bb[3]<HEIGHT,('clipped label',text,bb)
    draw.text(xy,text,font=f,fill=fill)
def wrap(draw,xy,text,chars=39,size=24,fill=MUTED):
    for i,line in enumerate(textwrap.wrap(text,chars)):txt(draw,(xy[0],xy[1]+i*(size+7)),line,size,fill)
def sep(la,lo,lb,lob):
    return 6371000*np.hypot(np.radians(lb-la),np.radians((lob-lo+180)%360-180)*np.cos(np.radians(la+lb)/2))
def aircraft_label(kind,native_id):
    return str(int(native_id[2:])) if kind=='ma' else native_id
specs=[
 ('sa',40,'Restricted-region navigation','Five irregular restricted regions; the controlled flight follows a safe detour.',(150,650),['KL001']),
 ('sa',93,'Head-on conflict avoidance','KL001 turns away from AC3 after an opposing encounter; recorded heading difference 163 degrees.',(130,380),['KL001','AC3']),
 ('sa',12,'Speed reduction near traffic','At 560-620 s, KL001 slows from 133 to 112 m/s with nearly constant heading beside AC2.',(520,700),['KL001','AC2']),
 ('sa',96,'Combined heading and speed changes','KL001 changes heading by 80 degrees and speed by 28 m/s during the 177-327 s encounter window.',(150,410),['KL001','AC4']),
 ('sa',60,'Recovery through dense traffic','Repeated close scripted encounters along a longer flight; the controlled aircraft arrives safely.',(200,750),['KL001']),
 ('ma',36,'Cooperative head-on resolution','KL001 and KL0010 both turn and change speed after an opposing encounter at 191 s.',(170,460),['KL001','KL0010']),
 ('ma',40,'Ten flights around restricted regions','All ten direct origin-to-destination lines intersect obstacles; all ten recorded flights arrive safely.',(250,850),['KL001','KL002']),
 ('ma',37,'Staggered crossing passage','KL006 passes a shared path crossing near 578 s; KL005 follows near 680 s. Observed order, not inferred intent.',(460,740),['KL006','KL005']),
 ('ma',8,'Spatial and temporal adjustments','At 311-461 s, KL006 changes speed by 43 m/s with a 4-degree heading range; KL008 turns by 33 degrees.',(290,560),['KL006','KL008']),
 ('ma',20,'Congested scenario: ten safe arrivals','Dense traffic with repeated close encounters and substantial route adjustments. All ten aircraft arrive safely.',(400,900),['KL001','KL002']),
]
def render(spec,index):
    kind,ep,title,note,focus,focusids=spec;r=next(x for x in SCREEN if x['track']==kind and x['episode']==ep);folder=A/kind/f'episode_{ep:04d}';s=json.loads((folder/'summary.json').read_text());sc=json.loads((folder/'scene.json').read_text());scene=sc['scene'];cfg=CFG[kind]
    assert s['model_sha256']==sha(D/cfg['model'])==(sha(cfg['source']) if Path(cfg['source']).is_file() else cfg['sha256'])==cfg['sha256']
    assert cfg['sha256']+'  '+cfg['model'] in (D/'SHA256SUMS.txt').read_text()
    assert sc['sha256']==s['scene_sha256'] and s['trace_sampling_seconds']==1
    t=pd.read_csv(folder/'trajectories.csv.gz');T=int(t.time.max());ids=list(t.agent.unique());groups={a:g.sort_values('time').reset_index(drop=True) for a,g in t.groupby('agent',sort=False)};own=[a for a in ids if groups[a].controlled.iloc[0]];n=len(own)
    assert n==(1 if kind=='sa' else 10) and len(ids)==(11 if kind=='sa' else 10)
    assert all(np.all(np.diff(g.time)==1) for g in groups.values());assert all(g.time.iloc[0]==0 for g in groups.values())
    m=s['aircraft_metrics'];assert all(x['waypoint_reached'] and not(x['intrusion_time'] or x['time_in_restricted_area'] or x['time_outside_sector']) for x in m.values())
    # Recompute native one-second separation, including all controlled pairs, before frame sampling.
    minimum=np.full(T+1,np.inf);pair_counts=np.zeros(T+1,dtype=int);script_counts=np.zeros(T+1,dtype=int)
    for i,a in enumerate(ids):
      ga=groups[a]
      for b in ids[i+1:]:
        gb=groups[b];length=min(len(ga),len(gb));v=sep(ga.lat.to_numpy()[:length],ga.lon.to_numpy()[:length],gb.lat.to_numpy()[:length],gb.lon.to_numpy()[:length])
        if a in own or b in own:
          minimum[:length]=np.minimum(minimum[:length],v);pair_counts[:length]+=(v<9260)
        else:script_counts[:length]+=(v<9260)
    native_min=float(minimum[1:].min());assert abs(native_min-s['minimum_observed_separation_m'])<1e-4,(kind,ep,native_min,s['minimum_observed_separation_m'])
    assert pair_counts[1:].sum()==0
    # Native restricted-region membership is checked in original longitude/latitude coordinates.
    polygons=[Polygon(np.asarray(o['vertices'])[:,::-1]) for o in scene['obstacles']]
    restricted=np.zeros(T+1,dtype=int);script_restricted=np.zeros(T+1,dtype=int)
    import shapely
    endpoint_boxes=[]
    for a in ids:
      g=groups[a];pts=shapely.points(g.lon.to_numpy(),g.lat.to_numpy());bad=np.zeros(len(g),dtype=bool)
      for p in polygons:bad|=shapely.contains(p,pts)
      if a in own:restricted[:len(g)]+=bad
      else:script_restricted[:len(g)]+=bad
    assert restricted[1:].sum()==0
    evidence=A/kind/f'episode_{ep:04d}';evidence.mkdir(parents=True,exist_ok=True)
    for name in ['scene.json','summary.json','trajectories.csv.gz']:
      
      if (folder/name).resolve()!=(evidence/name).resolve():shutil.copy2(folder/name,evidence/name)
    cen=np.array(scene['center']);scale=111120*np.array([1,np.cos(np.radians(cen[0]))]);proj=lambda p:(np.asarray(p)-cen)*scale/1000
    xy=proj(t[['lat','lon']])[:,::-1];sector=proj(scene['sector'])[:,::-1];allxy=np.vstack([xy,sector]);lo=allxy.min(0)-12;hi=allxy.max(0)+12
    # Square map inset with all recorded traffic included, including outside-sector scripted traffic.
    mapbox=(46,170,1220,970);fac=min((mapbox[2]-mapbox[0])/(hi[0]-lo[0]),(mapbox[3]-mapbox[1])/(hi[1]-lo[1]));mid=(lo+hi)/2;pixmid=np.array([(mapbox[0]+mapbox[2])/2,(mapbox[1]+mapbox[3])/2])
    def pixel(p):return (np.asarray(p)-mid)*np.array([fac,-fac])+pixmid
    pcoords={a:pixel(proj(g[['lat','lon']])[:,::-1]) for a,g in groups.items()}
    colors={a:('#0072B2' if kind=='sa' and a in own else GRAY if kind=='sa' else COLORS[own.index(a)]) for a in ids}
    base=Image.new('RGB',(WIDTH,HEIGHT),BG);d=ImageDraw.Draw(base);d.rounded_rectangle((28,146,1235,995),20,fill='white');d.rounded_rectangle((1260,146,1892,995),20,fill='white')
    txt(d,(42,24),f'{kind.upper()}  /  {index:02d}   {title}',40,strong=True)
    sid=f'{kind.upper()}-{s["stream_seed"]}-{ep:04d}'
    txt(d,(44,82),f'{sid}  |  Frozen {"R27" if kind=="sa" else "R19-C"} PPO  |  {cfg["trained_transitions"]:,} transitions',26,MUTED)
    sec=pixel(sector);d.polygon([tuple(p) for p in sec],fill='#fafcfe',outline='#52667c',width=3)
    for o in scene['obstacles']:
      pp=pixel(proj(o['vertices'])[:,::-1]);d.polygon([tuple(p) for p in pp],fill='#f1d9d8',outline='#b56c70',width=2)
    # Reference path is a saved obstacle-aware geometric benchmark, explicitly approximate.
    ref=False
    bp=folder/'r27_benchmark.json'
    if kind=='sa' and ep==40 and bp.exists():
      path=np.asarray(json.loads(bp.read_text())['aircraft']['KL001']['path_ne_m'])[:,::-1]/1000;path=pixel(path)
      for p,q in zip(path[:-1],path[1:]):
       length=np.linalg.norm(q-p)
       for z in np.arange(0,length,15):
        u=p+(q-p)*z/length;v=p+(q-p)*min(z+7,length)/length;d.line([tuple(u),tuple(v)],fill='#7a9bb0',width=2)
      ref=True
      if bp.resolve()!=(evidence/bp.name).resolve():shutil.copy2(bp,evidence/bp.name)
    # Native IDs remain data keys; displayed MA IDs use indices only.
    origins={a['ac_id']:a['start'] for a in scene['agents']};goals={a['ac_id']:a['goal'] for a in scene['agents']}
    for a in scene['intruder_routes']:origins[a['ac_id']]=a['waypoints'][0];goals[a['ac_id']]=a['waypoints'][-1]
    for a in ids:
      for isgoal,pos in [(False,origins[a]),(True,goals[a])]:
       x,y=pixel(proj(pos)[::-1]);c=colors[a];rad=5 if a not in own else 7
       if isgoal:d.line((x-7,y,x+7,y),fill=c,width=2);d.line((x,y-7,x,y+7),fill=c,width=2)
       else:d.ellipse((x-rad,y-rad,x+rad,y+rad),outline=c,width=2)
       # Endpoint text omitted for scripted traffic to keep the map legible; IDs match moving markers.
       if a in own:
        label=('D ' if isgoal else 'O ')+aircraft_label(kind,a);ww=d.textlength(label,font=fonts[18])+4
        for distance in [12,28,44,60,76,92]:
         found=False
         for dx,dy in [(distance,-23),(distance,4),(-ww-distance,-23),(-ww-distance,4),(0,-distance-23),(0,distance)]:
          xx=max(50,min(x+dx,1220-ww));yy=max(175,min(y+dy,948));box=(xx,yy,xx+ww,yy+22)
          if not any(box[0]<b[2]+3 and box[2]+3>b[0] and box[1]<b[3]+3 and box[3]+3>b[1] for b in endpoint_boxes):found=True;break
         if found:break
        endpoint_boxes.append(box)
        if distance>12:d.line((x,y,max(xx,min(x,xx+ww)),yy+10),fill=c,width=1)
        txt(d,(int(xx),int(yy)),label,18,c)
    txt(d,(48,1007),'O / circle: origin    + / D: destination    Triangle: heading    Trail: realized 1 s samples',22,MUTED)
    txt(d,(48,1038),'Rose polygons: restricted regions    Outline: sector    '+('Dashed: approximate obstacle-aware reference' if ref else 'Map: local east / north, km; no trajectory smoothing'),20,MUTED)
    # Compass and metric scale.
    d.line((84,241,84,193),fill=INK,width=3);d.polygon([(84,183),(78,196),(90,196)],fill=INK);txt(d,(76,154),'N',22)
    bar=20*fac;d.line((80,947,80+bar,947),fill=INK,width=4);txt(d,(80,916),'20 km',20,MUTED)
    # Uniform simulated-time mapping: constant playback rate, nearest native second, no interpolation.
    motion=290;sample=np.rint(np.linspace(0,T,motion)).astype(int);playback_rate=T*FPS/(motion-1)
    alltimes=[0]*30+sample.tolist()+[T]*40
    target=V/f'{kind.upper()}_{index:02d}_scenario_{ep:04d}.mp4';cmd=[str(FF),'-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{WIDTH}x{HEIGHT}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','1','-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    proc=None if PREVIEW_ONLY else subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));previews=[]
    for frame,tm in enumerate(alltimes):
      if PREVIEW_ONLY and frame not in [0,30+int(np.argmin(abs(sample-int(sum(focus)/2)))),340]:continue
      im=base.copy();dr=ImageDraw.Draw(im);active=sum(tm<int(m[a]['flight_time']) for a in own);arrived=n-active
      for a,g in groups.items():
       count=min(tm+1,len(g));points=pcoords[a][:count]
       if len(points)>1:dr.line([tuple(p) for p in points],fill=colors[a],width=4 if a in own else 2)
      boxes=list(endpoint_boxes)
      for a,g in groups.items():
       if tm>=len(g) or (a in own and tm>=m[a]['flight_time']):continue
       row=g.iloc[tm];x,y=pcoords[a][tm];ang=math.radians(row.heading);v=np.array([math.sin(ang),-math.cos(ang)]);u=np.array([math.cos(ang),math.sin(ang)]);rad=11 if a in own else 8
       pts=[np.array([x,y])+v*rad,np.array([x,y])-v*rad*.7+u*rad*.6,np.array([x,y])-v*rad*.35,np.array([x,y])-v*rad*.7-u*rad*.6];dr.polygon([tuple(p) for p in pts],fill=colors[a],outline=INK if a in own else GRAY)
       if a in focusids and focus[0]<=tm<=focus[1]:dr.ellipse((x-17,y-17,x+17,y+17),outline=colors[a],width=2)
       if kind=='sa' and a not in own:continue
       label=aircraft_label(kind,a);width=dr.textlength(label,font=fonts[20])+8
       options=[(dx,dy) for z in [15,35,55,75,95,115] for dx,dy in [(z,-23),(z,4),(-width-z,-23),(-width-z,5),(0,-z-23),(0,z)]]
       for dx,dy in options:
        xx=max(48,min(x+dx,1220-width));yy=max(171,min(y+dy,945));box=(xx,yy,xx+width,yy+24)
        if not any(box[0]<b[2] and box[2]>b[0] and box[1]<b[3] and box[3]>b[1] for b in boxes):break
       boxes.append(box);dr.rounded_rectangle(box,4,fill='white');txt(dr,(int(xx+4),int(yy)),label,20,colors[a])
      intro=frame<30;final=frame>=320
      phase='SCENARIO PREVIEW' if intro else 'FINAL OUTCOME' if final else 'NATIVE TRAJECTORY PLAYBACK'
      txt(dr,(1290,170),phase,24,'#0072B2',True)
      txt(dr,(1290,210),f'Simulation  {tm//60:02d}:{tm%60:02d}  /  {tm:,} s',32,strong=True)
      if not intro and not final:
       txt(dr,(1290,254),f'Playback {playback_rate:.1f}x  |  constant rate',22,MUTED)
      else:txt(dr,(1290,254),'Recorded native states; no interpolation',22,MUTED)
      txt(dr,(1290,295),f'Arrived {arrived}/{n}    Active {active}',28,strong=True)
      if kind=='sa':txt(dr,(1290,334),f'Blue: controlled | Gray: scripted ({sum(tm<len(groups[a]) for a in ids if a not in own)} active)',22,MUTED)
      else:txt(dr,(1290,334),'Ten controlled aircraft; fixed ID colors',22,MUTED)
      txt(dr,(1290,378),'AIRCRAFT        TAS (m/s)        STATUS',22,strong=True)
      for j,a in enumerate(ids):
       yy=415+j*30;g=groups[a];row=g.iloc[min(tm,len(g)-1)];status='arrived' if a in own and tm>=m[a]['flight_time'] else 'active' if tm<len(g) else 'off trace';speed='--' if status!='active' else f'{row.speed:6.1f}'
       dr.ellipse((1292,yy+7,1304,yy+19),fill=colors[a]);txt(dr,(1315,yy),aircraft_label(kind,a),22,colors[a]);txt(dr,(1495,yy),speed,22);txt(dr,(1688,yy),status,22,MUTED)
      yy=758
      if final:
       txt(dr,(1290,yy),f'SAFE ARRIVALS: {n}/{n}',26,'#147657',True)
       txt(dr,(1290,yy+39),f'Flight duration: {T:,} s'+(' (last arrival)' if kind=='ma' else ''),24)
       txt(dr,(1290,yy+75),f'Minimum separation: {native_min/1000:.3f} km',24)
       txt(dr,(1290,yy+111),'Separation violations: 0   |   Restricted: 0',22)
       txt(dr,(1290,yy+146),'Native safety records verified',22,MUTED)
      else:
       display_note=re.sub(r'\bKL\d+\b',lambda match:aircraft_label(kind,match.group()),note) if kind=='ma' else note
       wrap(dr,(1290,yy),display_note,chars=45,size=24)
      txt(dr,(1290,948),'Controlled safety: 0 sep / 0 restricted',22,'#147657')
      # All-pair script-only conflicts are reported separately; they are not SA-controlled violations.
      if kind=='sa':
       txt(dr,(1290,1008),f'Script-only sep: {script_counts[tm]} now | {script_counts[1:tm+1].sum()} pair-s total',20,MUTED)
       txt(dr,(1290,1038),f'Scripted restricted: {script_restricted[tm]} now | {script_restricted[1:tm+1].sum()} aircraft-s',20,MUTED)
      else:txt(dr,(1290,1008),'Separation threshold: 9.26 km (5 NM)',20,MUTED)
      if frame in [0,30+int(np.argmin(abs(sample-int(sum(focus)/2)))),340]:
       p=Q/f'{kind}_{ep:04d}_{frame:03d}.png';im.save(p);previews.append(str(p))
      if proc:proc.stdin.write(im.tobytes())
    if PREVIEW_ONLY:
        result=dict(track=kind,episode=ep,preview_paths=previews,source_safety_verified=True,preview_label_bounds_checked=True)
        dump(Q/f'{kind}_{ep:04d}_preview.json',result);return result
    proc.stdin.close();err=proc.stderr.read();ret=proc.wait();assert ret==0,err.decode()
    result=dict(track=kind,scenario_id=sid,episode=ep,stream_seed=s['stream_seed'],source_evaluation_stream=str(folder.parent),source_folder=str(folder),demonstrated_behavior=title,trajectory_evidence=note,focus_interval_s=list(focus),focus_aircraft=focusids,checkpoint_sha256=cfg['sha256'],checkpoint_transitions=cfg['trained_transitions'],scene_sha256=s['scene_sha256'],source_files={name:sha(folder/name) for name in ['scene.json','summary.json','trajectories.csv.gz']},video_path=str(target),video_sha256=sha(target),frames=len(alltimes),fps=FPS,playback_seconds=len(alltimes)/FPS,resolution=[WIDTH,HEIGHT],simulation_duration_s=T,arrivals=n,safe_arrivals=n,separation_violation_exposure_s=0,restricted_violation_exposure_s=0,minimum_observed_separation_m=native_min,native_sampling_s=1,all_native_points_retained_in_trails=True,script_only_conflicts_reported=kind=='sa',safety_matches_native_summary=True,label_bounds_checked=True,preview_paths=previews,frame_simulation_seconds=alltimes)
    result.update(playback_mapping='constant within each scenario; nearest native one-second record',playback_rate_multiplier=playback_rate,output_fps=FPS,interaction_slowdown=False,safety_scope='Controlled aircraft; SA scripted-pair separation is reported separately.')
    result.update(map_aircraft_labels={a:aircraft_label(kind,a) for a in own},aircraft_display_names={a:aircraft_label(kind,a) for a in ids},scripted_aircraft_map_labels=False)
    if kind=='sa':result.update(script_only_separation_pair_seconds=int(script_counts[1:].sum()),scripted_restricted_aircraft_seconds=int(script_restricted[1:].sum()))
    dump(Q/f'{kind}_{ep:04d}_manifest.json',result);print('RENDERED',sid,flush=True);return result

def main():
 flag='--kind' if '--kind' in sys.argv else '--track';selected=sys.argv[sys.argv.index(flag)+1] if flag in sys.argv else None
 results=json.loads((V/'demonstration_manifest.json').read_text())['scenarios'] if selected and (V/'demonstration_manifest.json').exists() else []
 results=[r for r in results if r['track']!=selected]
 for kind in ([selected] if selected else ['sa','ma']):
  for index,spec in enumerate([x for x in specs if x[0]==kind],1):results.append(render(spec,index))
  if PREVIEW_ONLY:continue
  rr=[r for r in results if r['track']==kind];concat=Q/f'{kind}_new_concat.txt';concat.write_text(''.join("file '"+r['video_path'].replace('\\','/')+"'\n" for r in rr));output=V/f'{kind.upper()}_demonstration.mp4'
  # Preserve superseded reels and provenance outside the submission directory.
  old=V/f'{kind}_demonstration.mp4';archive=Q/'previous_reels';archive.mkdir(exist_ok=True)
  if old.exists():
   if not (archive/f'{kind}_demonstration.mp4').exists():shutil.copy2(old,archive/f'{kind}_demonstration.mp4')
   old.unlink()
  pp=V/f'{kind}_provenance.json'
  if pp.exists() and not (archive/pp.name).exists():shutil.copy2(pp,archive/pp.name)
  run(['-v','error','-y','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(output)])
  dump(V/f'{kind}_provenance.json',dict(track=kind,model_sha256=CFG[kind]['sha256'],source='Saved completed official-generator fresh evaluation streams; no new simulations',scenarios=[{**r,'episode':r['episode'],'model_sha256':r['checkpoint_sha256']} for r in rr],video_sha256=sha(output),playback_seconds=90))
  print('COMBINED',output,flush=True)
 if PREVIEW_ONLY:
  dump(Q/'preview_verification.json',dict(scenarios=results,scope='Title, interaction and final frames only; native safety and all source records checked.'));return
 dump(V/'demonstration_manifest.json',dict(policies=CFG,scenarios=results,combined_videos=[str(V/f'{k}_demonstration.mp4') for k in ['SA','MA']],selection='Behavior-focused successful examples, not an aggregate performance claim.',scope='No controller changes, training, inference, simulations, or submission.'))
 print('Rendering complete',flush=True)
if __name__=='__main__':main()
