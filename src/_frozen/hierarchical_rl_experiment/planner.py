"""Batched alpha-specific state-lattice beam search; no learned or polynomial score."""
import numpy as np
from geometry import D,BC,V0,phi,occupancy,signed

DT=10.;STEPS=6;WIDTH=16
PRIMITIVES=np.array([(h/45.,v) for h in [0,-20,20,-45,45] for v in [0,-1,1]],float)
ALPHAS=np.array([1,2,4])

def advance(position,heading,speed,command,increment,low,high,goal=None):
    change=np.clip(command[...,0]*45,-25,25)
    dv=np.clip(speed+command[...,1]*increment,low,high)-speed
    # The current performance envelope constrains desired speed; never exceed the command's acceleration bound.
    dv=np.clip(dv,-increment,increment)
    direction=np.radians(heading+change/2)
    delta=DT*(speed+dv/2)[...,None]*np.stack([np.cos(direction),np.sin(direction)],-1)
    fraction=np.ones_like(speed)
    if goal is not None:
        to_goal=goal-position;length=np.linalg.norm(delta,axis=-1);unit=delta/np.maximum(length[...,None],1e-12)
        along=(to_goal*unit).sum(-1);perp2=(to_goal**2).sum(-1)-along**2
        entry=along-np.sqrt(np.maximum(0,5000**2-perp2))
        hit=(perp2<=5000**2)&(entry>=0)&(entry<=length)
        fraction=np.where(np.linalg.norm(to_goal,axis=-1)<=5000+1e-7,0,np.where(hit,entry/np.maximum(length,1e-12),1))
    return position+fraction[...,None]*delta,heading+fraction*change,speed+fraction*dv,DT*fraction

def traffic_forecast(state,own,model):
    indices=[i for i in range(len(state['ids'])) if i!=own]
    if not indices:return np.empty((0,1,STEPS+1,2))
    p=state['p'][indices];velocity=state['velocity'][indices]
    if model=='cv':return p[:,None,None]+np.arange(STEPS+1)[None,None,:,None]*DT*velocity[:,None,None]
    # Observed-state-only 5-hypothesis ensemble: hold, left, right, accelerate, decelerate.
    first=np.array([[0,0],[-20/45,0],[20/45,0],[0,1],[0,-1]])
    position=np.repeat(p[:,None],5,axis=1);heading=np.repeat(state['h'][indices,None],5,axis=1)
    speed=np.repeat(state['v'][indices,None],5,axis=1);paths=[position.copy()]
    for step in range(STEPS):
        command=np.broadcast_to(first,(len(indices),5,2)).copy()
        if step:command[:,:,0]=0
        position,heading,speed,_=advance(position,heading,speed,command,state['increment'][indices,None],state['vmin'][indices,None],state['vmax'][indices,None])
        paths.append(position.copy())
    return np.stack(paths,2)

def traffic_segment(p,q,elapsed,forecast,k):
    shape=elapsed.shape
    if len(forecast)==0:return np.zeros(shape),np.full(shape,np.inf),np.zeros(shape)
    start=forecast[:,:,k];delta=forecast[:,:,k+1]-start
    fraction=elapsed/DT
    midpoint=(p+q)/2
    other_mid=start+fraction[...,None,None,None]*delta/2
    distance=np.linalg.norm(midpoint[...,None,None,:]-other_mid,axis=-1)
    risk=np.maximum(0,1-(distance-D)/BC).mean(-1).sum(-1)
    rel=start-p[...,None,None,:]
    motion=fraction[...,None,None,None]*delta-(q-p)[...,None,None,:]
    t=np.clip(-(rel*motion).sum(-1)/np.maximum((motion**2).sum(-1),1e-12),0,1)
    minimum=np.linalg.norm(rel+t[...,None]*motion,axis=-1).min(axis=(-1,-2))
    minimum=np.where(elapsed>1e-9,minimum,np.inf)
    severity=elapsed*np.maximum(0,1-minimum/D)**2
    return risk,minimum,severity

def candidate_order(objective,outside,end_depth,minsep,severity,filtering):
    # Keys ordered highest priority first. Sector recovery remains possible when already outside.
    keys=[outside>1e-7,np.where(outside>1e-7,end_depth,0),outside]
    if filtering:keys += [minsep<D-1e-6,severity]
    keys += [objective,np.arange(len(objective))]
    return np.lexsort(tuple(keys[::-1]))

def unique_beam(order,p,h,v):
    bins=np.column_stack([np.rint(p/250).astype(int),np.rint((h%360)/5).astype(int),np.rint(v).astype(int)])
    _,first=np.unique(bins[order],axis=0,return_index=True)
    take=order[np.sort(first)[:WIDTH]]
    return np.pad(take,(0,max(0,WIDTH-len(take))),mode='edge')

def metrics_for_paths(paths,elapsed,commands,geo,forecast,goal,values):
    """Same diagnostic convention for old-library and beam proposals."""
    n=len(paths);raw=np.zeros((n,3));maximum=np.zeros((n,3));transformed=np.zeros((n,3));mins=np.full(n,np.inf)
    outside=np.zeros(n);restricted=np.zeros(n);severity=np.zeros(n)
    for k in range(STEPS):
        p,q=paths[:,k],paths[:,k+1];dt=elapsed[:,k];fixed=geo.risk((p+q)/2)
        traffic,sep,sev=traffic_segment(p,q,dt,forecast,k);risk=np.column_stack([fixed,traffic])
        raw+=risk*dt[:,None];maximum=np.maximum(maximum,np.where(dt[:,None]>0,risk,0));mins=np.minimum(mins,sep);severity+=sev
        outside+=dt*(1-occupancy(p,q,geo.sector));restricted+=dt*occupancy(p,q,geo.obstacle)
    terminal=np.stack([values[a](paths[:,-1]) for a in ALPHAS])
    return dict(raw_risk=raw,max_risk=maximum,min_separation=mins,severity=severity,outside=outside,restricted=restricted,
        travel=elapsed.sum(1),terminal_all=terminal,end_depth=np.maximum(0,-signed(paths[:,-1],geo.sector,True)))

class Planner:
    def traffic_segment(self,p,q,elapsed,forecast,k,own):
        return traffic_segment(p,q,elapsed,forecast,k)
    def __init__(self,geo,goals,configuration):
        self.geo=geo;self.goals=goals;self.conf=configuration;self.values={}
        for name,goal in goals.items():
            self.values[name]={a:geo.value(goal,a) if configuration['global_value'] else lambda p,g=goal:np.maximum(0,np.linalg.norm(p-g,axis=-1)-5000)/V0 for a in ALPHAS}
    def candidates(self,state,own):
        goal=self.goals[state['ids'][own]];values=self.values[state['ids'][own]]
        forecast=traffic_forecast(state,own,self.conf['traffic'])
        if self.conf['library']=='old':return self.old_candidates(state,own,goal,values,forecast)
        p=np.broadcast_to(state['p'][own],(3,1,2)).copy();h=np.full((3,1),state['h'][own]);v=np.full((3,1),state['v'][own])
        paths=p[:,:,None,:];commands=np.zeros((3,1,0,2));durations=np.zeros((3,1,0))
        cost=np.zeros((3,1));mins=np.full((3,1),np.inf);severity=np.zeros((3,1));outside=np.zeros((3,1));restricted=np.zeros((3,1))
        raw=np.zeros((3,1,3));maximum=raw.copy();components=raw.copy()
        for k in range(STEPS):
            b=p.shape[1];n=b*len(PRIMITIVES);cmd=np.tile(PRIMITIVES,(3,b,1))
            p0=np.repeat(p,15,axis=1);hh=np.repeat(h,15,axis=1);vv=np.repeat(v,15,axis=1)
            q,hnext,vnext,dt=advance(p0,hh,vv,cmd,state['increment'][own],state['vmin'][own],state['vmax'][own],goal)
            fixed=self.geo.risk((p0+q)/2);traffic,sep,sev=self.traffic_segment(p0,q,dt,forecast,k,own)
            risk=np.concatenate([fixed,traffic[...,None]],-1)
            inside=occupancy(p0,q,self.geo.obstacle);out=1-occupancy(p0,q,self.geo.sector)
            transformed=phi(risk,ALPHAS[:,None,None]);transformed[...,0]=np.maximum(transformed[...,0],inside*phi(1.,ALPHAS[:,None]))
            newcomponents=np.repeat(components,15,axis=1)+transformed*dt[...,None]*np.array([1,1,2])
            newcost=np.repeat(cost,15,axis=1)+dt+np.sum(transformed*dt[...,None]*np.array([1,1,2]),axis=-1)
            newmins=np.minimum(np.repeat(mins,15,axis=1),sep);newseverity=np.repeat(severity,15,axis=1)+sev
            newoutside=np.repeat(outside,15,axis=1)+out*dt;newrestricted=np.repeat(restricted,15,axis=1)+inside*dt
            newraw=np.repeat(raw,15,axis=1)+risk*dt[...,None];newmaximum=np.maximum(np.repeat(maximum,15,axis=1),np.where(dt[...,None]>0,risk,0))
            terminal=np.stack([values[a](q[i]) for i,a in enumerate(ALPHAS)])
            captured=np.repeat(durations.sum(-1),15,axis=1)+dt<(k+1)*DT-1e-7
            terminal=np.where(captured,0.,terminal)
            enddepth=np.maximum(0,-signed(q,self.geo.sector,True))
            indices=[]
            for i in range(3):
                order=candidate_order(newcost[i]+terminal[i],newoutside[i],enddepth[i],newmins[i],newseverity[i],self.conf['filter'])
                indices.append(unique_beam(order,q[i],hnext[i],vnext[i]))
            idx=np.array(indices);ai=np.arange(3)[:,None]
            paths=np.concatenate([np.repeat(paths,15,axis=1),q[:,:,None,:]],axis=2)[ai,idx]
            commands=np.concatenate([np.repeat(commands,15,axis=1),cmd[:,:,None,:]],axis=2)[ai,idx]
            durations=np.concatenate([np.repeat(durations,15,axis=1),dt[:,:,None]],axis=2)[ai,idx]
            p=q[ai,idx];h=hnext[ai,idx];v=vnext[ai,idx]
            cost=newcost[ai,idx];mins=newmins[ai,idx];severity=newseverity[ai,idx];outside=newoutside[ai,idx];restricted=newrestricted[ai,idx]
            raw=newraw[ai,idx];maximum=newmaximum[ai,idx];components=newcomponents[ai,idx]
        result=[]
        for i,a in enumerate(ALPHAS):
            terminal=0. if durations[i,0].sum()<STEPS*DT-1e-7 else float(values[a](p[i,0]));result.append(dict(alpha=int(a),path=paths[i,0],commands=commands[i,0],durations=durations[i,0],
                objective=float(cost[i,0]+terminal),local_cost=float(cost[i,0]),terminal=terminal,travel=float(durations[i,0].sum()),
                raw_risk=raw[i,0],max_risk=maximum[i,0],components=components[i,0],min_separation=float(mins[i,0]),severity=float(severity[i,0]),
                outside=float(outside[i,0]),restricted=float(restricted[i,0]),end_depth=float(max(0,-signed(p[i,0],self.geo.sector,True))),
                remaining_nominal=float(max(0,np.linalg.norm(p[i,0]-goal)-5000)/V0)))
        return result,forecast
    def old_candidates(self,state,own,goal,values,forecast):
        # Designated ablation only: old 21 goal-relative actions and 30-second return-to-goal forecast.
        from scripts.maneuver_policy import forecast as old_forecast
        p=state['p'][own];h=state['h'][own];v=state['v'][own];distance=np.linalg.norm(goal-p)
        bearing=np.degrees(np.arctan2((goal-p)[1],(goal-p)[0]));relative=(bearing-h+180)%360-180
        turns=np.repeat(np.clip(relative+np.array([-60,-35,-15,0,15,35,60])*np.clip((distance-5000)/14000,0,1),-45,45),3)
        targets=150*state['ratio'][own]*np.tile([1,.9,1.1],7)
        command=np.column_stack([turns/45,np.clip((targets-v)/state['increment'][own],-1,1)])
        paths,elapsed=old_forecast(p,h,v,turns,targets,goal,state['increment'][own]/10,horizon=60,hold=30)
        hh=np.full(21,h);vv=np.full(21,v);sequence=[]
        for k in range(STEPS):
            delta=goal-paths[:,k];desired=h+turns if k<3 else np.degrees(np.arctan2(delta[:,1],delta[:,0]))
            change=(desired-hh+180)%360-180
            u=np.column_stack([np.clip(change,-45,45)/45,np.clip((targets-vv)/state['increment'][own],-1,1)])
            sequence.append(np.where(elapsed[:,k,None]>0,u,0));hh+=np.clip(change,-25,25);vv+=u[:,1]*state['increment'][own]
        sequence=np.stack(sequence,axis=1)
        raw=metrics_for_paths(paths,elapsed,None,self.geo,forecast,goal,values);result=[]
        allrisk=[]
        gaussian=self.conf.get('field')=='gaussian'
        for k in range(STEPS):
            x,y=paths[:,k],paths[:,k+1];mid=(x+y)/2
            risk=np.column_stack([self.geo.risk(mid),traffic_segment(x,y,elapsed[:,k],forecast,k)[0]])
            if gaussian:
                risk[:,0]=np.logaddexp(0,-signed(mid,self.geo.obstacle)/3000)
                qb=np.logaddexp(0,-signed(mid,self.geo.sector,True)/5000);risk[:,1]=qb+2*qb**2
                other=[j for j in range(len(state['ids'])) if j!=own]
                if other:
                    prediction=state['p'][other]+(k*10+elapsed[:,k,None,None]/2)*state['velocity'][other]
                    relative=mid[:,None]-prediction;theta=np.radians(state['h'][other])
                    along=relative[...,0]*np.cos(theta)+relative[...,1]*np.sin(theta)
                    cross=-relative[...,0]*np.sin(theta)+relative[...,1]*np.cos(theta)
                    risk[:,2]=np.exp(-.5*((along/13890)**2+(cross/9260)**2)).sum(-1)
                else:risk[:,2]=0
            allrisk.append(risk)
        allrisk=np.stack(allrisk,1)
        raw['raw_risk']=(allrisk*elapsed[...,None]).sum(1);raw['max_risk']=np.where(elapsed[...,None]>0,allrisk,0).max(1)
        for a in ALPHAS:
            parts=np.zeros((21,3))
            for k in range(STEPS):
                x,y=paths[:,k],paths[:,k+1];risk=allrisk[:,k]
                trans=phi(risk,a);trans[:,0]=np.maximum(trans[:,0],occupancy(x,y,self.geo.obstacle)*phi(np.log(2.) if gaussian else 1.,a))
                parts+=trans*elapsed[:,k,None]*np.array([1,1,2])
            terminal=values[a](paths[:,-1]);objective=elapsed.sum(1)+parts.sum(1)+terminal
            j=candidate_order(objective,raw['outside'],raw['end_depth'],raw['min_separation'],raw['severity'],self.conf['filter'])[0]
            result.append(dict(alpha=int(a),path=paths[j],commands=sequence[j],durations=elapsed[j],objective=float(objective[j]),
                local_cost=float(objective[j]-terminal[j]),terminal=float(terminal[j]),travel=float(elapsed[j].sum()),raw_risk=raw['raw_risk'][j],
                max_risk=raw['max_risk'][j],components=parts[j],min_separation=float(raw['min_separation'][j]),severity=float(raw['severity'][j]),
                outside=float(raw['outside'][j]),restricted=float(raw['restricted'][j]),end_depth=float(raw['end_depth'][j]),
                remaining_nominal=float(max(0,np.linalg.norm(paths[j,-1]-goal)-5000)/V0)))
        return result,forecast
    def select(self,candidates):
        if self.conf['alpha']=='selector':
            key=lambda c:(c['outside']>1e-7,c['end_depth'] if c['outside']>1e-7 else 0,c['outside'],c['min_separation']<D-1e-6,c['severity'],c['restricted'],c['travel']+c['remaining_nominal'],c['alpha'])
            chosen=min(range(3),key=lambda i:key(candidates[i]))
        else:chosen=list(ALPHAS).index(self.conf['alpha'])
        c=candidates[chosen];needs_sep=self.conf['filter'] or self.conf['alpha']=='selector'
        fallback=c['outside']>1e-7 or (needs_sep and c['min_separation']<D-1e-6)
        return chosen,bool(fallback)
