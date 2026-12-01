"""Current geometry only; exact original polygons remain in the lower controller."""
import r52_boot
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from shapely.geometry import Polygon,MultiPoint
from environment import OfficialEnergyEnv

POSITION_SCALE=100000.
VELOCITY_SCALE=200.
NORMALS=np.c_[np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)]

def support(vertices):
    vertices=np.asarray(vertices)
    b=(vertices@NORMALS.T).max(0)
    assert np.all(vertices@NORMALS.T<=b+1e-6)
    return b

def normalized_support(vertices):
    b=support(vertices)
    # Round toward +infinity: naive float32 casting can shrink a half-plane.
    result=np.nextafter((b/POSITION_SCALE).astype(np.float32),np.float32(np.inf))
    assert np.all(np.asarray(vertices)@NORMALS.T<=result.astype(float)*POSITION_SCALE+1e-8)
    return result

def envelope(b):
    vertices=[]
    for i in range(8):
        for j in range(i+1,8):
            matrix=NORMALS[[i,j]]
            if abs(np.linalg.det(matrix))<1e-10:continue
            p=np.linalg.solve(matrix,np.asarray(b)[[i,j]])
            if np.all(NORMALS@p<=b+1e-6):vertices.append(p)
    return MultiPoint(vertices).convex_hull

def geometry_features(sector,obstacles):
    rows=[]
    for vertices in obstacles:
        b=support(vertices);poly=Polygon(vertices);env=envelope(b)
        assert env.buffer(1e-5).covers(poly)
        rows.append((tuple(np.mean(vertices,axis=0))+tuple(b),normalized_support(vertices)))
    rows.sort(key=lambda x:x[0]);assert len(rows)<=5
    bs=np.zeros((5,8),np.float32);mask=np.zeros(5,np.float32)
    for i,(_,b) in enumerate(rows):bs[i]=b;mask[i]=1
    return bs,mask,normalized_support(sector)

def dimension(kind,variant):
    velocity=variant=='velocity'
    return (101 if velocity else 79)+8 if kind=='sa' else (115 if velocity else 95)+8

def encode(state,goals,geometry,kind,variant):
    velocity=variant=='velocity';n=len(state['ids'])
    if kind=='sa':
        a=state['ids'][0]
        own=np.r_[state['p'][0]/POSITION_SCALE,state['velocity'][0]/VELOCITY_SCALE if velocity else [],goals[a]/POSITION_SCALE]
        traffic=np.zeros((10,4 if velocity else 2),np.float32);mask=np.zeros(10,np.float32)
        assert n-1<=10
        for j in range(1,n):
            traffic[j-1]=np.r_[state['p'][j]/POSITION_SCALE,state['velocity'][j]/VELOCITY_SCALE if velocity else []];mask[j-1]=1
        components=[own,traffic.ravel(),mask]
    else:
        aircraft=np.zeros((10,6 if velocity else 4),np.float32);mask=np.zeros(10,np.float32)
        assert n<=10
        for i,a in enumerate(state['ids']):
            aircraft[i]=np.r_[state['p'][i]/POSITION_SCALE,state['velocity'][i]/VELOCITY_SCALE if velocity else [],goals[a]/POSITION_SCALE];mask[i]=1
        components=[aircraft.ravel(),mask]
    b,obstacle_mask,sector=geometry
    result=np.concatenate([*components,b.ravel(),obstacle_mask,sector]).astype(np.float32)
    assert result.shape==(dimension(kind,variant),) and np.isfinite(result).all()
    return result

class CompactEnv(gym.Wrapper):
    def __init__(self,kind='sa',stream_seed=None,variant='position',**kwargs):
        assert variant in ['position','velocity']
        super().__init__(OfficialEnergyEnv(kind,stream_seed,**kwargs));self.variant=variant
        self.observation_space=spaces.Box(-np.inf,np.inf,(dimension(kind,variant),),np.float32)
    def __getattr__(self,name):
        if name.startswith('__'):raise AttributeError(name)
        return getattr(self.env,name)
    def compact(self,state=None):return encode(self.env.state if state is None else state,self.env.goals,self.geometry,self.env.kind,self.variant)
    def reset(self,**kwargs):
        old,info=self.env.reset(**kwargs)
        sector=self.env.project(self.env.scene.sector)
        obstacles=[self.env.project(o.vertices) for o in self.env.scene.obstacles]
        self.geometry=geometry_features(sector,obstacles)
        return self.compact(),info
    def step(self,action):
        old,r,term,trunc,info=self.env.step(action)
        obs=np.zeros(self.observation_space.shape,np.float32) if term else self.compact()
        return obs,r,term,trunc,info

