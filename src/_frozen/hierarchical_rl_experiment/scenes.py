"""Unchanged north/east projection used by the selected controllers."""
import numpy as np
def project_scene(scene):
    center=np.asarray(scene.center);scale=111120*np.array([1.,np.cos(np.radians(center[0]))])
    project=lambda p:(np.asarray(p)-center)*scale
    return project,project(scene.sector),[project(o.vertices) for o in scene.obstacles],{a.ac_id:project(a.goal) for a in scene.agents}
