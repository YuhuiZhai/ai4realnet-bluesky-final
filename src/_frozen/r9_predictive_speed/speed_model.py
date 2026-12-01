"""Native incremental CAS targets plus the frozen calibrated heading predictor.

Native acceleration is integrated at 1 Hz for TAS endpoints. Displacement retains
the existing calibrated 10-second midpoint surrogate; this is not a native safety
certificate. All performance data are fixed, public aircraft configuration data.
"""
import r9_boot
from r9_boot import SPEED
import json
import numpy as np
from bluesky.tools import aero
from bluesky.traffic.performance.openap import thrust
from calibrated_predictor import advance

SPEC=json.loads((SPEED/'checks/native_specs_ma.json').read_text())
ALT=SPEC['altitude_m'];DCAS=SPEC['speed_delta_cas_mps'];KNOT_DELTA=20/3
LOW=SPEC['minimum_tas_mps'];HIGH=SPEC['maximum_tas_mps'];CRUISE=SPEC['initial_tas_mps']
P=SPEC['performance_parameters'];GRID=np.linspace(LOW,HIGH,2049)
rho=aero.vdensity(ALT);q=.5*rho*GRID**2*P['Sref'];cl=P['mass']*aero.g0/q
drag=q*(P['cd0_clean']+P['k_clean']*cl**2)
tr=thrust.compute_max_thr_ratio(np.zeros(len(GRID)),np.full(len(GRID),P['engbpr']),GRID,np.full(len(GRID),ALT),np.zeros(len(GRID)),np.full(len(GRID),P['engnum']*P['engthrmax']))
AX=np.maximum(.5,(tr*P['engnum']*P['engthrmax']-drag)/P['mass'])

def target_action(tas,target):
    cas=aero.vtas2cas(np.asarray(tas),ALT);desired=aero.vtas2cas(np.clip(target,LOW,HIGH),ALT)
    return np.clip((desired/aero.kts-cas*1.94384)/KNOT_DELTA,-1,1)

def endpoint(tas,u):
    cas=aero.vtas2cas(tas,ALT)
    desired=aero.vcas2tas(np.clip((cas*1.94384+u*KNOT_DELTA)*aero.kts,67,163),ALT)
    v=np.array(tas,copy=True,dtype=float);samples=[]
    for _ in range(10):
        cap=np.interp(v,GRID,AX);v+=np.clip(desired-v,-cap,cap);samples.append(v.copy())
    return v,np.stack(samples,-1)

def step(p,h,v,u,goals):
    end,samples=endpoint(v,u[...,1]);dv=end-v
    # Calling the original predictor with an effective endpoint increment keeps
    # its bank cap, midpoint distance and capture convention unchanged.
    effective=np.stack([u[...,0],np.sign(dv)],-1)
    return advance(p,h,v,effective,np.abs(dv),LOW,HIGH,goals)

def profile(target,release=1e9,after=CRUISE,label='target'):
    return dict(target=float(np.clip(target,LOW,HIGH)),release=float(release),after=float(np.clip(after,LOW,HIGH)),label=label)
