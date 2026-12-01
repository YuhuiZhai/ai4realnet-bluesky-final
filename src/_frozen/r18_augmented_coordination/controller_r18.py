"""R16-B foundation with native-order prediction and bounded fine validation."""
import r18_boot
import copy,inspect,textwrap,time,types
import numpy as np,shapely
from controller_r16 import R16Mixin,R16SA,R16MA,hard_horizon
from controller_r10 import R10Mixin
from horizon_controller import HorizonMixin
import prediction_r18 as prediction
from geometry_r15 import LAT_ACCEL,LONG_ACCEL

source=textwrap.dedent(inspect.getsource(R10Mixin.execute))
source=source.replace("assert not m['both_ok'].any() or m['both_ok'][bestindex]","bestindex,bestchoice=self.refine_choice(bp,bd,bu,state,choice,m,bestindex,started)")
source=source.replace('bestindex,bestchoice=self.refine_choice(bp,bd,bu,state,choice,m,bestindex,started)', 'bestindex,bestchoice=self.refine_choice(bp,bd,bu,state,choice,m,bestindex,started)\n    m,choice,bestindex,bestchoice=self.augment_choice(bp,bd,bu,specs,state,pars,m,choice,bestindex,started,order)')
namespace=dict(R10Mixin.execute.__globals__,HorizonMixin=types.SimpleNamespace(execute=hard_horizon));exec(compile(source,'r17_predictive_execute','exec'),namespace);predictive_execute=namespace['execute']

class R18Mixin(R16Mixin):
    search_execute=predictive_execute
    def initialize_r18(self,variant,e):
        self.initialize_r16('R16-B',e);self.r18_variant=variant;prediction.configure(e.scene.center);self.predictor_installation=prediction.install()
        self.augmentation_rows=[];self._augmentation={};self._last_selected_paths={};self.fine_rows=[];self.fine_predictions=[];self.coordination_rows=[];self.priority_history={};self._selected_fine=None;self._fine_evaluations=0

    def fine_check(self,state,u):
        n=u.shape[0];ids=state['ids'][:n];s={k:np.asarray(state[k])[:n] for k in ['p','h','v']};goals=np.array([self.goals[a] for a in ids]);fine=prediction.rollout(s,u,goals);p=fine['path'];dt=fine['dt'];active=dt>0
        lines=shapely.linestrings(np.stack([p[:,:-1],p[:,1:]],-2));clear=shapely.distance(lines,self.geo.obstacle);reserve=(LAT_ACCEL+LONG_ACCEL)*dt**2/8
        static=bool(np.all((clear>=500+reserve-1e-7)|~active));sector=bool(np.all(shapely.covers(self.geo.sector,lines)|~active));contact=float(((clear<=reserve)&active).sum());minimum=np.inf
        allp=p;alldt=dt
        if self.single:
            intr=state['p'][1:,None]+np.arange(p.shape[1])[None,:,None]*state['velocity'][1:,None];allp=np.concatenate([p,intr]);alldt=np.concatenate([dt,np.ones((len(intr),dt.shape[1]))]);ii=np.zeros(len(intr),int);jj=np.arange(1,len(intr)+1)
        else:ii,jj=np.triu_indices(n,1)
        if len(ii):
            ll=allp/prediction.SCALE+prediction.CENTER;delta=ll[ii]-ll[jj];delta[...,0]*=np.pi/180*6371000.;delta[...,1]*=np.cos(np.radians((ll[ii,:,0]+ll[jj,:,0])/2))*np.pi/180*6371000.
            r=delta[:,:-1];velocity=np.diff(delta,axis=1);t=np.clip(-np.sum(r*velocity,-1)/np.maximum(np.sum(velocity**2,-1),1e-15),0,1);distance=np.linalg.norm(r+t[...,None]*velocity,axis=-1);live=(alldt[ii]>0)&(alldt[jj]>0);minimum=float(np.where(live,distance,np.inf).min())
        result=dict(safe=static and sector and minimum>=11000,static_safe=static,sector_safe=sector,minimum_separation_m=minimum,minimum_obstacle_clearance_m=float(np.where(active,clear,np.inf).min()),obstacle_contact_seconds=contact,fine=fine)
        return result

    def refine_choice(self,bp,bd,bu,state,choice,m,bestindex,started):
        coarse=m['both_ok'].copy();m['coarse_ok']=coarse;ordered=[bestindex]+[i for i in sorted(range(len(choice)),key=lambda i:self.key(m,i)) if i!=bestindex];checked=[];self._selected_fine=None
        # Three distinct designs suffice for this bounded validation stage.
        seen=set();m['both_ok']=np.zeros(len(choice),bool);m['fine_checked']=np.zeros(len(choice),bool)
        for index in ordered:
            design=tuple(choice[index])
            if design in seen:continue
            if checked and (len(checked)>=3 or time.perf_counter()-started>1.78):break
            seen.add(design);u=bu[choice[index],np.arange(bu.shape[1])];f=self.fine_check(state,u);self._fine_evaluations+=1;m['fine_checked'][index]=True;m['both_ok'][index]=coarse[index] and f['safe'];checked.append((index,f))
            if m['both_ok'][index]:bestindex=index;self._selected_fine=f;break
        if self._selected_fine is None:
            bestindex,f=min(checked,key=lambda item:(not item[1]['safe'],item[1]['obstacle_contact_seconds']+max(0,9260-item[1]['minimum_separation_m'])/1000,self.key(m,item[0])))
            self._selected_fine=f
        self._refine_meta=dict(coarse_safe_candidates=int(coarse.sum()),fine_validated_candidates=len(checked),fine_safe_candidates=int(sum(f['safe'] and coarse[i] for i,f in checked)))
        return bestindex,choice[bestindex]

    def augment_choice(self,bp,bd,bu,specs,state,pars,m,choice,bestindex,started,order):
        fine=self._selected_fine;coarse=m['coarse_ok'];inc=choice[bestindex].copy()
        self._augmentation=dict(time=state['time'],ids=state['ids'][:len(inc)],variant=self.r18_variant,original_evaluations=len(choice),additional_ordinary_evaluations=0,priority_evaluations=0,selected_source='original',incumbent_index=int(bestindex),selected_index=int(bestindex),incumbent_objective=float(m['objective'][bestindex]),selected_objective=float(m['objective'][bestindex]),objective_improvement=0.,ranking_improved=False,invariant_violation=False,original_coarse_feasible=int(coarse.sum()),additional_coarse_feasible=0,original_fine_validations=self._refine_meta['fine_validated_candidates'],additional_fine_validations=0,original_seconds=time.perf_counter()-started,additional_seconds=0.,generation_seconds=0.,additional_skipped=False,additional_truncated=False,incumbent_choice=inc.copy(),selected_choice=inc.copy(),incumbent_safe=bool(m['both_ok'][bestindex]),selected_safe=bool(m['both_ok'][bestindex]),original_best_objective=float(np.min(m['objective'])),best_additional_objective=None,additional_designs=[],groups=[],priorities=np.ones(len(inc)),attempts=[],priority_reversals=0,incumbent_path=bp[inc,np.arange(len(inc))].copy())
        return m,choice,bestindex,inc

    def execute(self,state,action,commit=True):
        self.nav.reset();self.viability_cache={};self._augmentation={};self._selected_fine=None;self._refine_meta={};self._fine_evaluations=0
        return self.search_execute(state,action,commit)

    def finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit):
        if not self._augmentation:
            self._augmentation=dict(time=state['time'],variant=self.r18_variant,selected_source='runtime_fallback',original_evaluations=0,additional_ordinary_evaluations=0,priority_evaluations=0,additional_skipped=True,additional_truncated=False,invariant_violation=False,original_seconds=time.perf_counter()-started,additional_seconds=0.,generation_seconds=0.,original_fine_validations=0,additional_fine_validations=0)
        detail['audit'].update({k:v for k,v in self._augmentation.items() if isinstance(v,(bool,int,float,str))});self.augmentation_rows.append(copy.deepcopy(self._augmentation))
        self._last_selected_paths={a:chosen[a]['path'].copy() for a in chosen};self._last_selected_time=state['time']
        u=np.array([chosen[a]['commands'] for a in chosen]);fine=self._selected_fine or self.fine_check(state,u);self._selected_fine=fine
        for i,a in enumerate(chosen):chosen[a]['commands']=fine['fine']['commands'][i]
        detail['audit'].update(self._refine_meta);detail['audit'].update(fine_validated=True,fine_safe=fine['safe'],fine_minimum_separation_m=fine['minimum_separation_m'],fine_minimum_obstacle_clearance_m=fine['minimum_obstacle_clearance_m'],native_heading_sanitized=True)
        detail['audit']['emergency']=detail['audit']['emergency'] or not fine['safe']
        self.fine_rows.append(dict(time=state['time'],variant=self.r18_variant,**{k:v for k,v in fine.items() if k!='fine'},**self._refine_meta))
        full=int(state['time'])%30==0;last=None if full else 11
        self.fine_predictions.append(dict(time=state['time'],ids=list(chosen),path=fine['fine']['path'][:,:last],heading=fine['fine']['heading'][:,:last],speed=fine['fine']['speed'][:,:last],dt=fine['fine']['dt'][:,:None if full else 10],full_horizon=full))
        # Correct the inherited short-fallback logging horizon before diagnostics.
        self.horizon=10*u.shape[1]
        return R16Mixin.finish_r10(self,state,chosen,detail,original,started,candidates,specs,choice,shadow,truncated,cap_hit,commit)

class R18SA(R18Mixin,R16SA):pass
class R18MA(R18Mixin,R16MA):pass
