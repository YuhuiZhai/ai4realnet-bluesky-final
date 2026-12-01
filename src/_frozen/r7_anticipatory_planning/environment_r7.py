import r7_boot
from r7_boot import ROOT,dump,clean
import gzip,json
from r6_environment import R6Env
from horizon_controller import PROFILES,HorizonSA,HorizonMA
from navigation import GuidanceGeometry

class R7Env(R6Env):
    def __init__(self,kind='sa',stream_seed=None,profile='H60',**kwargs):
        self.r7_profile=profile;super().__init__(kind,stream_seed,profile='SF11000',reward_mode='stock',**kwargs)
    def reset(self,**kwargs):
        obs,info=super().reset(**kwargs);e=self.env;options=PROFILES[self.r7_profile].copy()
        if self.r7_profile=='Combined' and (ROOT/'combined_options.json').exists():options=json.loads((ROOT/'combined_options.json').read_text())['tracks'][e.kind]
        if options['guidance']:
            e.controller.close();e.geo=GuidanceGeometry(e.project(e.scene.sector),[e.project(o.vertices) for o in e.scene.obstacles]);e.controller=(HorizonSA if e.kind=='sa' else HorizonMA)(e.geo,e.goals)
        else:e.controller.__class__=HorizonSA if e.kind=='sa' else HorizonMA
        e.controller.conf=dict(static=5,dynamic=5,penalty=True,safety=True,buffer=11000.)
        e.controller.options=options;e.controller.r7_profile=self.r7_profile;e.controller.horizon=options['horizon'];e.controller.record_predictions=bool(e.record_dir);e.controller.r7_predictions=[]
        return obs,info
    def step(self,action):
        obs,r,term,trunc,info=super().step(action)
        if term or trunc:
            e=self.env;summary=e.last_summary;summary.update(r7_profile=self.r7_profile,r7_options=e.controller.options,planning_horizon_s=e.controller.horizon)
            if e.record_dir:
                with gzip.open(e.folder/'predictions.json.gz','wt',encoding='utf-8',compresslevel=1) as f:json.dump(clean(e.controller.r7_predictions),f,separators=(',',':'))
                if e.controller.options['guidance']:dump(e.folder/'navigation_audit.json',{a:dict(**v.graph_audit,connector_fallbacks=v.connector_fallbacks) for a,v in e.controller.values.items()})
                dump(e.folder/'summary.json',summary)
        return obs,r,term,trunc,info
