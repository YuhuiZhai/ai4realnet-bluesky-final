"""Snapshot priorities; only traffic objective sensitivity is changed."""
import numpy as np
from scipy.special import expit
from planner import Planner, advance, traffic_forecast, traffic_segment, DT, STEPS
from geometry import D, BC

def sensitivity(log_priority):
    z=np.asarray(log_priority,float)
    n=len(z);weights=np.ones((n,n))
    # Compute each unordered pair once so clipping preserves complementarity.
    i,j=np.triu_indices(n,1)
    w=np.clip(2*expit(z[j]-z[i]),.25,1.75)
    weights[i,j]=w;weights[j,i]=2-w
    return weights

def reference_risks(state,geo,model='ensemble'):
    risks=[];paths=[]
    for i in range(len(state['ids'])):
        p=state['p'][i].copy();h=state['h'][i];v=state['v'][i]
        forecast=traffic_forecast(state,i,model);total=0.;path=[p.copy()]
        for k in range(STEPS):
            q,h,v,dt=advance(p,h,v,np.zeros(2),state['increment'][i],state['vmin'][i],state['vmax'][i])
            fixed=geo.risk((p+q)/2)
            traffic=traffic_segment(p,q,dt,forecast,k)[0]
            total += dt*(fixed.sum()+2*traffic)
            p=q;path.append(p.copy())
        risks.append(total/(STEPS*DT));paths.append(path)
    return np.array(risks),np.array(paths)

class PriorityPlanner(Planner):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.previous={}

    def prepare(self,state):
        self.ids=list(state['ids'])
        self.risks,self.reference_paths=reference_risks(state,self.geo,self.conf['traffic'])
        rho=self.conf.get('rho',1.)
        self.smoothed=np.array([(1-rho)*self.previous.get(a,r)+rho*r for a,r in zip(self.ids,self.risks)])
        self.previous.update(zip(self.ids,self.smoothed))
        if 'manual' in self.conf:
            # Persist identity when one of the two aircraft arrives.
            manual=dict(zip(self.goals,self.conf['manual']))
            self.log_priority=np.log([manual[a] for a in self.ids])
        else:self.log_priority=self.conf['beta']*self.smoothed
        self.weights=sensitivity(self.log_priority)
        # Log-priority is authoritative if the displayed exponential overflows.
        self.priorities=np.exp(np.minimum(self.log_priority,np.log(np.finfo(float).max)-1))
        self.priority_clipped=self.log_priority>np.log(np.finfo(float).max)-1
        return self.risks,self.priorities,self.weights

    def traffic_segment(self,p,q,elapsed,forecast,k,own):
        risk,minimum,severity=traffic_segment(p,q,elapsed,forecast,k)
        if not len(forecast):return risk,minimum,severity
        w=self.weights[own,np.arange(len(self.ids))!=own]
        if np.all(w==1):return risk,minimum,severity  # exact P0 arithmetic
        start=forecast[:,:,k];delta=forecast[:,:,k+1]-start
        other_mid=start+(elapsed/DT)[...,None,None,None]*delta/2
        distance=np.linalg.norm(((p+q)/2)[...,None,None,:]-other_mid,axis=-1)
        per_aircraft=np.maximum(0,1-(distance-D)/BC).mean(-1)
        return (per_aircraft*w).sum(-1),minimum,severity

