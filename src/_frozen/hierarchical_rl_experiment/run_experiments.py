"""Native outcome diagnostic retained from the research implementation."""
import numpy as np
def deadlock_flags(times,distances):
    """Gain of best-so-far distance <500m/120s, continuously for >=60s.

    Evaluated on decision snapshots, exactly as the targeted diagnosis. This
    is a progress detector, not an inference that traffic caused the stall.
    """
    times=np.asarray(times,float);best=np.minimum.accumulate(np.asarray(distances,float))
    flags=np.zeros(len(times),bool);gain=np.full(len(times),np.nan);start=None
    for i,t in enumerate(times):
        j=np.searchsorted(times,t-120,side='right')-1
        valid=j>=0 and t-times[j]>=120-1e-7
        if valid:gain[i]=best[j]-best[i]
        if valid and gain[i]<500:
            if start is None:start=t
            flags[i]=t-start>=60-1e-7
        else:start=None
    return flags,gain
