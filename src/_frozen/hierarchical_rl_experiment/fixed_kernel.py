"""Exact alpha=1 specialization of the frozen three-alpha lattice search.

Only the independent alpha batch dimension changes from three to one.  The
primitive order, arithmetic, beam pruning and candidate diagnostics are kept
identical to planner.Planner.candidates; phi is deliberately not simplified.
"""
import numpy as np
from geometry import V0, phi, occupancy, signed
from planner import DT, STEPS, PRIMITIVES, advance, traffic_forecast, candidate_order, unique_beam
from priority import PriorityPlanner

FIXED_ALPHAS = np.array([1])


class FixedAlphaPriorityPlanner(PriorityPlanner):
    def __init__(self, geo, goals, configuration):
        if configuration['alpha'] != 1 or configuration['library'] != 'beam':
            raise ValueError('The specialized kernel requires alpha=1 and library=beam')
        self.geo=geo;self.goals=goals;self.conf=configuration;self.values={};self.previous={}
        for name,goal in goals.items():
            self.values[name]={a:geo.value(goal,a) if configuration['global_value'] else lambda p,g=goal:np.maximum(0,np.linalg.norm(p-g,axis=-1)-5000)/V0 for a in FIXED_ALPHAS}

    def candidates(self,state,own):
        goal=self.goals[state['ids'][own]];values=self.values[state['ids'][own]]
        forecast=traffic_forecast(state,own,self.conf['traffic'])
        p=np.broadcast_to(state['p'][own],(1,1,2)).copy();h=np.full((1,1),state['h'][own]);v=np.full((1,1),state['v'][own])
        paths=p[:,:,None,:];commands=np.zeros((1,1,0,2));durations=np.zeros((1,1,0))
        cost=np.zeros((1,1));mins=np.full((1,1),np.inf);severity=np.zeros((1,1));outside=np.zeros((1,1));restricted=np.zeros((1,1))
        raw=np.zeros((1,1,3));maximum=raw.copy();components=raw.copy()
        for k in range(STEPS):
            b=p.shape[1];n=b*len(PRIMITIVES);cmd=np.tile(PRIMITIVES,(1,b,1))
            p0=np.repeat(p,15,axis=1);hh=np.repeat(h,15,axis=1);vv=np.repeat(v,15,axis=1)
            q,hnext,vnext,dt=advance(p0,hh,vv,cmd,state['increment'][own],state['vmin'][own],state['vmax'][own],goal)
            fixed=self.geo.risk((p0+q)/2);traffic,sep,sev=self.traffic_segment(p0,q,dt,forecast,k,own)
            risk=np.concatenate([fixed,traffic[...,None]],-1)
            inside=occupancy(p0,q,self.geo.obstacle);out=1-occupancy(p0,q,self.geo.sector)
            transformed=phi(risk,FIXED_ALPHAS[:,None,None]);transformed[...,0]=np.maximum(transformed[...,0],inside*phi(1.,FIXED_ALPHAS[:,None]))
            newcomponents=np.repeat(components,15,axis=1)+transformed*dt[...,None]*np.array([1,1,2])
            newcost=np.repeat(cost,15,axis=1)+dt+np.sum(transformed*dt[...,None]*np.array([1,1,2]),axis=-1)
            newmins=np.minimum(np.repeat(mins,15,axis=1),sep);newseverity=np.repeat(severity,15,axis=1)+sev
            newoutside=np.repeat(outside,15,axis=1)+out*dt;newrestricted=np.repeat(restricted,15,axis=1)+inside*dt
            newraw=np.repeat(raw,15,axis=1)+risk*dt[...,None];newmaximum=np.maximum(np.repeat(maximum,15,axis=1),np.where(dt[...,None]>0,risk,0))
            terminal=np.stack([values[a](q[i]) for i,a in enumerate(FIXED_ALPHAS)])
            captured=np.repeat(durations.sum(-1),15,axis=1)+dt<(k+1)*DT-1e-7
            terminal=np.where(captured,0.,terminal)
            enddepth=np.maximum(0,-signed(q,self.geo.sector,True))
            indices=[]
            for i in range(1):
                order=candidate_order(newcost[i]+terminal[i],newoutside[i],enddepth[i],newmins[i],newseverity[i],self.conf['filter'])
                indices.append(unique_beam(order,q[i],hnext[i],vnext[i]))
            idx=np.array(indices);ai=np.arange(1)[:,None]
            paths=np.concatenate([np.repeat(paths,15,axis=1),q[:,:,None,:]],axis=2)[ai,idx]
            commands=np.concatenate([np.repeat(commands,15,axis=1),cmd[:,:,None,:]],axis=2)[ai,idx]
            durations=np.concatenate([np.repeat(durations,15,axis=1),dt[:,:,None]],axis=2)[ai,idx]
            p=q[ai,idx];h=hnext[ai,idx];v=vnext[ai,idx]
            cost=newcost[ai,idx];mins=newmins[ai,idx];severity=newseverity[ai,idx];outside=newoutside[ai,idx];restricted=newrestricted[ai,idx]
            raw=newraw[ai,idx];maximum=newmaximum[ai,idx];components=newcomponents[ai,idx]
        result=[]
        for i,a in enumerate(FIXED_ALPHAS):
            terminal=0. if durations[i,0].sum()<STEPS*DT-1e-7 else float(values[a](p[i,0]));result.append(dict(alpha=int(a),path=paths[i,0],commands=commands[i,0],durations=durations[i,0],
                objective=float(cost[i,0]+terminal),local_cost=float(cost[i,0]),terminal=terminal,travel=float(durations[i,0].sum()),
                raw_risk=raw[i,0],max_risk=maximum[i,0],components=components[i,0],min_separation=float(mins[i,0]),severity=float(severity[i,0]),
                outside=float(outside[i,0]),restricted=float(restricted[i,0]),end_depth=float(max(0,-signed(p[i,0],self.geo.sector,True))),
                remaining_nominal=float(max(0,np.linalg.norm(p[i,0]-goal)-5000)/V0)))
        return result,forecast
