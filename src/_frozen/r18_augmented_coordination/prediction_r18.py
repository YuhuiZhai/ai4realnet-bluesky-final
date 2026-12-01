"""Vectorized native-order 1 Hz kinematics; official actions remain every 10 s.

Fixed-altitude A320/no-wind model for this official competition configuration.
No simulator state is read by the predictor. Inputs are observed state and actions.
"""
import r18_boot
import numpy as np
from bluesky.tools import aero
from speed_model import GRID,AX,LOW,HIGH,ALT
from core.tools import kwikqdrdist

CENTER=np.array([52.,4.]);SCALE=111120*np.array([1.,np.cos(np.radians(52.))])
TURN=float(np.degrees(aero.g0*np.tan(np.radians(25.))))
LAST=None

def configure(center):
    global CENTER,SCALE
    CENTER=np.asarray(center,float);SCALE=111120*np.array([1.,np.cos(np.radians(CENTER[0]))])

def canonical_commands(h,u):
    """Match float32 action transport and avoid scientific-notation HDG tokens."""
    u=np.asarray(u,dtype=np.float32).astype(float).copy()
    target=(np.asarray(h)+u[...,0]*45+180)%360-180
    bad=(abs(target)<1e-4)&(target!=0)
    target=np.where(bad,np.where(target<0,-.001,.001),target)
    corrected=np.clip((target-np.asarray(h)+180)%360-180,-45,45)/45
    u[...,0]=np.where(bad,corrected.astype(np.float32).astype(float),u[...,0])
    return u

def interval(p,h,v,u,goal=None,sanitize=True,previous_heading=None,record=True):
    p=np.array(p,dtype=float,copy=True);h=np.array(h,dtype=float,copy=True);v=np.array(v,dtype=float,copy=True)
    command=canonical_commands(h,u) if sanitize else np.asarray(u,dtype=np.float32).astype(float)
    target_h=(h+45*command[...,0]+180)%360-180
    if not sanitize and previous_heading is not None:
        reject=(abs(target_h)<1e-4)&(target_h!=0)
        target_h=np.where(reject,previous_heading,target_h)
    cas=aero.vtas2cas(v,ALT);target_cas=((cas+command[...,1]*(20/3)/1.94384)*1.94384)*aero.kts
    target_v=aero.vcas2tas(np.clip(target_cas,67.,163.),ALT)
    ll=p/SCALE+CENTER;alive=np.ones(v.shape,bool);duration=np.zeros(v.shape,float)
    goal_ll=None if goal is None else np.asarray(goal)/SCALE+CENTER
    if goal_ll is not None:alive=kwikqdrdist(ll[...,0],ll[...,1],goal_ll[...,0],goal_ll[...,1])[1]*1852>=5000
    pp=[p.copy()];hh=[h.copy()];vv=[v.copy()];dd=[]
    for _ in range(10):
        cap=np.interp(v,GRID,AX);next_v=v+np.clip(target_v-v,-cap,cap)
        delta=(target_h-h+180)%360-180;limit=TURN/np.maximum(next_v,1e-9)
        next_h=(h+np.clip(delta,-limit,limit))%360
        lat=ll[...,0]+np.degrees(next_v*np.cos(np.radians(next_h))/aero.Rearth)
        lon=ll[...,1]+np.degrees(next_v*np.sin(np.radians(next_h))/np.cos(np.radians(lat))/aero.Rearth)
        next_ll=np.stack([lat,lon],-1);ll=np.where(alive[...,None],next_ll,ll)
        h=np.where(alive,next_h,h);v=np.where(alive,next_v,v);p=(ll-CENTER)*SCALE
        dd.append(alive.astype(float));duration+=alive
        pp.append(p.copy());hh.append(h.copy());vv.append(v.copy())
        if goal_ll is not None:alive &= kwikqdrdist(ll[...,0],ll[...,1],goal_ll[...,0],goal_ll[...,1])[1]*1852>=5000
    detail=dict(path=np.stack(pp,-2),heading=np.stack(hh,-1),speed=np.stack(vv,-1),dt=np.stack(dd,-1),commands=command)
    return p,h,v,duration,detail

def step(p,h,v,u,goals=None):
    global LAST
    p,h,v,d,LAST=interval(p,h,v,u,goals)
    # Candidate logs and eventual execution must contain the same canonical action.
    if isinstance(u,np.ndarray) and u.flags.writeable:u[...] = LAST['commands']
    return p,h,v,d

def advance(position,heading,speed,command,increment=None,low=None,high=None,goal=None):
    return step(position,heading,speed,command,goal)

def rollout(state,commands,goals=None):
    commands=np.asarray(commands).copy();p=np.asarray(state['p']).copy();h=np.asarray(state['h']).copy();v=np.asarray(state['v']).copy();parts=[];heads=[];speeds=[];dur=[]
    for k in range(commands.shape[-2]):
        p,h,v,d,info=interval(p,h,v,commands[...,k,:],goals);commands[...,k,:]=info['commands'];parts.append(info['path'][...,:-1,:]);heads.append(info['heading'][...,:-1]);speeds.append(info['speed'][...,:-1]);dur.append(info['dt'])
    return dict(path=np.concatenate(parts+[p[...,None,:]],-2),heading=np.concatenate(heads+[h[...,None]],-1),speed=np.concatenate(speeds+[v[...,None]],-1),dt=np.concatenate(dur,-1),commands=commands)

def install():
    """Rebind experiment-owned predictor imports, including cloned function globals."""
    import sys,types,importlib
    modules=['planner','priority','fixed_kernel','directional_kernel','motion','calibrated_predictor','continuous','single_agent','risk_controller','horizon_controller','controller_r9','controller_r10','controller_r15','controller_r16']
    visited=set()
    def bind(function):
        if not isinstance(function,types.FunctionType) or id(function.__globals__) in visited:return
        g=function.__globals__;visited.add(id(g))
        if 'advance' in g:g['advance']=advance
        if 'step' in g and getattr(g['step'],'__module__','')=='speed_model':g['step']=step
    for name in modules:
        module=importlib.import_module(name)
        for value in list(vars(module).values()):
            bind(value)
            if isinstance(value,type) and value.__module__==name:
                for f in vars(value).values():bind(f)
        if hasattr(module,'advance'):module.advance=advance
    from horizon_controller import proposals
    for f in proposals.values():bind(f)
    return dict(modules=modules,global_namespaces=len(visited),integration_seconds=1,action_seconds=10)
