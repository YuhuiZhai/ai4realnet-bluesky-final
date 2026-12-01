"""Boundary-inclusive polygon checks and a conservative chord envelope.

The acceleration envelope bounds deviation from a chord of the SAME curved
path endpoints. It does not certify inaccurate predicted endpoints as native
truth; the independently configurable obstacle buffer addresses that residual.
"""
import numpy as np
import shapely
LAT_ACCEL=9.80665*np.tan(np.radians(25.));LONG_ACCEL=2.37
def segment_checks(paths,dt,obstacle,buffer_m=0.,swept=True):
    start=paths[...,:-1,:];end=paths[...,1:,:];lines=shapely.linestrings(np.stack([start,end],-2));active=dt>1e-9
    margin=(LAT_ACCEL+LONG_ACCEL)*dt**2/8 if swept else np.zeros_like(dt)
    distance=shapely.distance(lines,obstacle)
    hit=active&(distance<=buffer_m+margin+1e-7)
    exact=active&shapely.intersects(obstacle,lines)
    return dict(hit=hit,exact=exact,clearance=distance,margin=margin,active=active)

def geometry_metrics(paths,dt,obstacle,buffer_m=0.):
    c=segment_checks(paths,dt,obstacle,buffer_m);contact=c['hit'].sum((1,2));near=(np.maximum(0,buffer_m+c['margin']-c['clearance'])*c['active']).sum((1,2))
    return dict(geometric_safe=contact==0,geometric_contacts=contact,exact_segment_contacts=c['exact'].sum((1,2)),geometric_clearance=np.where(c['active'],c['clearance'],np.inf).min((1,2)),geometric_deficit=near,geometric_contact_s=(c['hit']*dt).sum((1,2)))
