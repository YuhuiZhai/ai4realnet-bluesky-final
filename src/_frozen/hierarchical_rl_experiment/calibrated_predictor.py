"""Explicit, process-local predictor ablation; the primary files stay unchanged.

The only numerical change is the per-tick heading cap: the documented 25 degree
bank law evaluated at observed initial TAS replaces the fixed 25 degree cap.
The original speed update, midpoint displacement, and straight-segment capture
rule are preserved. This is an endpoint surrogate, not one-second integration
or an exact copy of the simulator. No future simulator state is inspected.
"""
import importlib
import sys
import numpy as np

LABEL = 'bank25_initial_tas_midpoint_v1'
DT = 10.
GRAVITY = 9.80665
BANK_DEGREES = 25.
TURN_CONSTANT = float(np.degrees(GRAVITY*np.tan(np.radians(BANK_DEGREES)))*DT)
_installed = False


def advance(position, heading, speed, command, increment, low, high, goal=None):
    cap = TURN_CONSTANT/np.maximum(speed,1e-9)
    change = np.clip(command[...,0]*45,-cap,cap)
    dv = np.clip(speed+command[...,1]*increment,low,high)-speed
    dv = np.clip(dv,-increment,increment)
    direction = np.radians(heading+change/2)
    delta = DT*(speed+dv/2)[...,None]*np.stack([np.cos(direction),np.sin(direction)],-1)
    fraction = np.ones_like(speed)
    if goal is not None:
        to_goal=goal-position;length=np.linalg.norm(delta,axis=-1);unit=delta/np.maximum(length[...,None],1e-12)
        along=(to_goal*unit).sum(-1);perp2=(to_goal**2).sum(-1)-along**2
        entry=along-np.sqrt(np.maximum(0,5000**2-perp2))
        hit=(perp2<=5000**2)&(entry>=0)&(entry<=length)
        fraction=np.where(np.linalg.norm(to_goal,axis=-1)<=5000+1e-7,0,np.where(hit,entry/np.maximum(length,1e-12),1))
    return position+fraction[...,None]*delta,heading+fraction*change,speed+fraction*dv,DT*fraction


def install_for_configuration(configuration):
    """Install before policy import in an explicitly labeled isolated process.

Binding all existing imports prevents standard fixed-alpha planning, directional
planning, traffic hypotheses, graph references, and model rollout from silently
using different motion laws. Reverting within the same process is forbidden.
"""
    global _installed
    label = configuration.get('predictor','original')
    if label == 'original':
        if _installed: raise RuntimeError('Primary and calibrated runs require separate processes')
        return dict(predictor='original', installed=False)
    if label != LABEL: raise ValueError(f'Unknown predictor label: {label}')
    if not _installed and 'directional_policy' in sys.modules:
        raise RuntimeError('Install calibrated predictor before importing DirectionalPolicy')
    modules = ['planner','priority','fixed_kernel','directional_kernel','motion']
    # planner goes first so imports performed below bind the new function.
    for name in modules:
        module = importlib.import_module(name)
        module.advance = advance
    _installed = True
    return dict(predictor=LABEL, installed=True, process_local=True, rebound_modules=modules,
                bank_degrees=BANK_DEGREES, gravity_mps2=GRAVITY, turn_constant=TURN_CONSTANT,
                integration='Original midpoint displacement and original straight-segment capture')
