"""Passive process-local native telemetry and rejected-command observer."""
import r18_boot
from r18_boot import *
import bluesky as bs
import bluesky.stack.argparser as argparser
from bluesky.stack.stackbase import Stack
import numpy as np
import pandas as pd

class NativeObserver:
    def __init__(self,clock):
        self.clock=clock;self.commands=[];self.rejected=[];self.samples=[];self.seen=set();self.original_stack=bs.stack.stack;self.original_hdg=argparser.txt2hdg
        def stack(*commands,**kwargs):
            for command in commands:
                if str(command).startswith(('HDG ','SPD ')):self.commands.append(dict(time=self.clock(),command=str(command)))
            return self.original_stack(*commands,**kwargs)
        def heading(txt,*args,**kwargs):
            try:return self.original_hdg(txt,*args,**kwargs)
            except Exception as error:
                self.rejected.append(dict(time=self.clock(),command=Stack.current,heading_token=txt,error=str(error)));raise
        bs.stack.stack=stack;argparser.txt2hdg=heading
    def capture(self,ids):
        t=float(self.clock())
        for a in ids:
            j=bs.traf.id2idx(a)
            if j<0 or (t,a) in self.seen:continue
            self.seen.add((t,a));self.samples.append(dict(time=t,agent=a,lat=float(bs.traf.lat[j]),lon=float(bs.traf.lon[j]),heading=float(bs.traf.hdg[j]),speed=float(bs.traf.tas[j]),cas=float(bs.traf.cas[j]),ground_speed=float(bs.traf.gs[j]),ax=float(bs.traf.ax[j]),axmax=float(bs.traf.perf.axmax[j]),bank_deg=float(np.degrees(bs.traf.ap.bankdef[j])),selected_heading=float(bs.traf.ap.trk[j]),selected_speed_cas=float(bs.traf.selspd[j]),phase=int(bs.traf.perf.phase[j])))
    def save(self,folder):
        folder=Path(folder);pd.DataFrame(self.samples).to_csv(folder/'native_dynamics.csv.gz',index=False);pd.DataFrame(self.commands,columns=['time','command']).to_csv(folder/'native_commands.csv.gz',index=False);dump(folder/'native_rejected_commands.json',self.rejected)
    def close(self):bs.stack.stack=self.original_stack;argparser.txt2hdg=self.original_hdg
