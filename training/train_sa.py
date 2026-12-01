from pathlib import Path
import os,sys
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from src.policy import bootstrap
bootstrap('sa')
"""On-policy masked PPO; exact saved pools are used for every optimization pass."""
import r27_boot
from r27_boot import *
import argparse,multiprocessing,traceback
import numpy as np,pandas as pd,torch
from policy_r27 import CandidatePolicy,load_policy,tensors,batch,save_policy,gae,VALUE_SCALE
from environment_r27 import CandidateEnv
SOURCE_ROOT=ROOT
ROOT=Path(os.environ.get('AIRSPACE_TRAIN_OUT',str(PACKAGE/'training_runs/sa'))).resolve()
TRAIN_STREAM=92701001
START=utc();TRAIN_STOP=os.environ.get('AIRSPACE_TRAIN_STOP','9999-12-31T23:59:59+00:00')
for name in ['training','checkpoints','checks']:(ROOT/name).mkdir(parents=True,exist_ok=True)

def worker(pipe,number):
    env=None
    try:
        from src.policy import initialize_simulator
        initialize_simulator()
        torch.set_num_threads(1);env=CandidateEnv(TRAIN_STREAM+number*10000,record_dir=ROOT/f'training/native/worker_{number}',tag='R27-PPO',panel='training');obs,_=env.reset();pipe.send(('ok',obs))
        while True:
            command=pipe.recv()
            if command[0]=='close':break
            _,action,inference,metadata=command;obs,reward,done,_,info=env.step(action,inference,metadata);selection={k:v for k,v in info['selection'].items() if k!='candidates'}
            small=dict(selection=selection,official_reward=info['official_reward'],base_reward=info['base_reward'],bootstrap_terminal=info['bootstrap_terminal'])
            if done:
                small['summary']=info['summary'];obs,_=env.reset()
            pipe.send(('ok',(obs,reward,done,small)))
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except Exception:pass
    finally:
        if env:env.close()
        pipe.close()

def receive(pipe):
    if not pipe.poll(45):raise TimeoutError('Native worker did not respond')
    status,value=pipe.recv()
    if status!='ok':raise RuntimeError(value)
    return value

def train(target=8192,workers=2,rollout=128):
    torch.set_num_threads(1);torch.manual_seed(POLICY_SEED);rng=np.random.default_rng(POLICY_SEED);model=CandidatePolicy();save_policy(ROOT/'checkpoints/residual_initial.pt',model,steps=0,seed=POLICY_SEED);model.train();torch.manual_seed(POLICY_SEED);optimizer=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
    context=multiprocessing.get_context('spawn');processes=[];pipes=[];started=time.perf_counter();steps=0;updates=0;episodes=[];records=[];choices_total=0
    for number in range(workers):
        parent,child=context.Pipe();process=context.Process(target=worker,args=(child,number),daemon=True);process.start();child.close();processes.append(process);pipes.append(parent)
    dump(ROOT/'training/configuration.json',dict(utc=utc(),started=START,train_stop=TRAIN_STOP,target=target,workers=workers,rollout_per_worker=rollout,seed=POLICY_SEED,streams=[TRAIN_STREAM+j*10000 for j in range(workers)],learning_rate=3e-4,gamma=.99,gae_lambda=.95,clip=.2,entropy=.01,value_coef=.5,value_scale=VALUE_SCALE,gradient_clip=.5,epochs=6,minibatch=128,pids=[p.pid for p in processes],reward='-.01 * realized aircraft-seconds - incremental separation/restricted/sector aircraft-seconds + 2 arrivals - 20 official timeouts; gamma-consistent feasible-distance potential shaping',potential='Phi=-.01*sum(clipped remaining feasible distance)/maximum TAS; terminal Phi=0; all official 3000-s timeouts are terminal task outcomes, rollout cuts bootstrap',initial_policy_sha256=sha(ROOT/'checkpoints/residual_initial.pt'),source_hashes={p.name:sha(p) for p in [SOURCE_ROOT/'controller_r27.py',SOURCE_ROOT/'environment_r27.py',SOURCE_ROOT/'policy_r27.py',Path(__file__)]}))
    def checkpoint():
        path=ROOT/f'checkpoints/residual_{steps:06d}.pt';save_policy(path,model,optimizer,steps=steps,updates=updates,seed=POLICY_SEED,utc=utc(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state)
        dump(ROOT/f'checkpoints/checkpoint_{steps:06d}.json',dict(utc=utc(),steps=steps,updates=updates,path=str(path),sha256=sha(path),elapsed_seconds=time.perf_counter()-started));return path
    reason='target';last_checkpoint=None
    try:
        observations=[receive(p) for p in pipes];last_checkpoint=checkpoint()
        collect_stop=(datetime.datetime.fromisoformat(TRAIN_STOP)-datetime.timedelta(seconds=40)).isoformat()
        while steps<target and not expired(collect_stop):
            storage={k:[] for k in observations[0]};actions=[];log_probs=[];values=[];rewards=[];dones=[];choice_masks=[];selection_rows=[];old_residual=[];old_prior=[];old_entropy=[]
            for t in range(rollout):
                if expired(collect_stop):reason='absolute training cutoff (40-second shutdown reserve)';break
                current=batch(observations);start=time.perf_counter();act=model.act(tensors(current));inference=time.perf_counter()-start
                for k in storage:storage[k].append(current[k].copy())
                aa=act['actions'].numpy();lp=act['log_probs'].numpy();vv=act['values'].numpy();cm=act['choice'].numpy();actions.append(aa);log_probs.append(lp);values.append(vv);choice_masks.append(cm);old_residual.append(act['residual'].numpy());old_prior.append(act['prior'].numpy());old_entropy.append(act['entropy'].numpy())
                for i,p in enumerate(pipes):
                    metadata=dict(policy_log_probability=float(lp[i]),policy_value=float(vv[i]),policy_entropy=float(act['entropy'][i]),probabilities=act['probabilities'][i].numpy(),residual_logits=act['residual'][i].numpy(),deterministic_logits=act['prior'][i].numpy(),learned=True,training_steps=steps)
                    p.send(('step',int(aa[i]) if current['mask'][i].any() else -1,inference,metadata))
                outcomes=[receive(p) for p in pipes];observations=[x[0] for x in outcomes];rewards.append([x[1] for x in outcomes]);dones.append([x[2] for x in outcomes]);steps+=workers;choices_total+=int(cm.sum())
                for i,(_,reward,done,info) in enumerate(outcomes):
                    s=info['selection'];selection_rows.append(dict(worker=i,training_steps=steps,time=s['time'],valid_count=s['valid_count'],selected_incumbent=s['selected_incumbent'],safety_override=s['safety_override'],no_safe_fallback=s['no_safe_fallback'],selected_objective_gap=s['selected_objective_gap'],decision_seconds=s['decision_seconds'],official_reward=info['official_reward'],training_reward=reward))
                    # A shield override retains the sampled action/log probability.
                    # Its native outcome belongs to that sampled shielded action.
                    if done:
                        summary=info['summary'];episodes.append(dict(training_steps=steps,worker=i,episode=summary['episode_index'],scene_sha256=summary['scene_sha256'],stream_seed=summary['stream_seed'],official_reward=summary['episode_reward'],training_reward=summary['training_episode_reward'],arrival=summary['arrival_rate'],safe_arrival=summary['safe_arrival_fraction'],system_time_s=sum(m['flight_time'] for m in summary['aircraft_metrics'].values()),folder=str(ROOT/f'training/native/worker_{i}/episode_{summary["episode_index"]:04d}')))
                if t%16==0:dump(ROOT/'training/progress.json',dict(utc=utc(),steps=steps,updates=updates,episodes=len(episodes),meaningful_choices=choices_total,steps_per_second=steps/max(1,time.perf_counter()-started),elapsed_seconds=time.perf_counter()-started))
            if not rewards:break
            last_values=model.act(tensors(batch(observations)),True)['values'].numpy();reward_array=np.asarray(rewards,np.float32);value_array=np.asarray(values,np.float32);done_array=np.asarray(dones,np.float32);adv,returns=gae(reward_array,value_array,done_array,last_values)
            obs_arrays={k:np.asarray(v) for k,v in storage.items()};length=len(rewards)*workers;flat={k:v.reshape((length,)+v.shape[2:]) for k,v in obs_arrays.items()};action_array=np.asarray(actions).reshape(-1);old_logp=np.asarray(log_probs).reshape(-1);target_returns=returns.reshape(-1);advantages=adv.reshape(-1);choice=np.asarray(choice_masks).reshape(-1);normalized=advantages.copy()
            if choice.any():normalized=(normalized-normalized[choice].mean())/(normalized[choice].std()+1e-8)
            save_policy(ROOT/f'training/behavior_{steps:06d}.pt',model,steps=steps);saved=ROOT/f'training/rollout_{steps:06d}.npz';np.savez_compressed(saved,**obs_arrays,actions=np.asarray(actions),old_log_probabilities=np.asarray(log_probs),old_values=value_array,rewards=reward_array,dones=done_array,last_values=last_values,advantages=adv,returns=returns,policy_gradient_mask=np.asarray(choice_masks),deterministic_logits=np.asarray(old_prior),residual_logits=np.asarray(old_residual))
            diagnostics=[];model.train()
            for epoch in range(6):
                if expired(TRAIN_STOP):break
                for indices in np.array_split(rng.permutation(length),max(1,int(np.ceil(length/128)))):
                    if expired(TRAIN_STOP):break
                    bx=tensors({k:v[indices] for k,v in flat.items()});distribution,new_values,residual,prior,count=model(bx);action_tensor=torch.as_tensor(action_array[indices]);new_logp=distribution.log_prob(action_tensor);old=torch.as_tensor(old_logp[indices]);logratio=new_logp-old;ratio=logratio.exp();aa=torch.as_tensor(normalized[indices]);mask=torch.as_tensor(choice[indices],dtype=torch.float32);den=mask.sum().clamp_min(1)
                    actor=(-torch.minimum(ratio*aa,ratio.clamp(.8,1.2)*aa)*mask).sum()/den;critic=(((new_values-torch.as_tensor(target_returns[indices]))/VALUE_SCALE)**2).mean();entropy=(distribution.entropy()*mask).sum()/den;loss=actor+.5*critic-.01*entropy
                    optimizer.zero_grad();loss.backward();actor_grad=float(torch.linalg.vector_norm(model.actor[-1].weight.grad));critic_grad=float(torch.linalg.vector_norm(model.critic[-1].weight.grad));gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),.5));optimizer.step()
                    with torch.no_grad():kl=float((((ratio-1)-logratio)*mask).sum()/den);clipped=float(((abs(ratio-1)>.2).float()*mask).sum()/den)
                    diagnostics.append(dict(actor_loss=float(actor.detach()),critic_loss=float(critic.detach()),entropy=float(entropy.detach()),approx_kl=kl,clip_fraction=clipped,gradient_norm=gradient,actor_output_gradient=actor_grad,critic_output_gradient=critic_grad))
            updates+=1;diag=pd.DataFrame(diagnostics).mean().to_dict();allmask=flat['mask'];resids=np.asarray(old_residual).reshape(length,K);priors=np.asarray(old_prior).reshape(length,K);means=(resids*allmask).sum(1)/allmask.sum(1).clip(1);centered=resids-means[:,None];selections=pd.DataFrame(selection_rows)
            row=dict(utc=utc(),steps=steps,updates=updates,episodes=len(episodes),rollout_decisions=length,meaningful_choices=int(choice.sum()),meaningful_choice_fraction=float(choice.mean()),selected_incumbent_fraction=float(selections.selected_incumbent.mean()),safety_override_fraction=float(selections.safety_override.mean()),no_safe_fraction=float(selections.no_safe_fallback.mean()),official_reward_sum=float(selections.official_reward.sum()),training_reward_mean=float(reward_array.mean()),training_reward_sum=float(reward_array.sum()),critic_explained_variance=float(1-np.var(target_returns-value_array.reshape(-1))/max(1e-8,np.var(target_returns))),advantage_mean=float(advantages.mean()),advantage_sd=float(advantages.std()),advantage_p05=float(np.quantile(advantages,.05)),advantage_p95=float(np.quantile(advantages,.95)),residual_absolute_mean=float(abs(resids[allmask]).mean()) if allmask.any() else 0.,residual_centered_rms=float(np.sqrt(np.mean(centered[allmask]**2))) if allmask.any() else 0.,deterministic_logit_absolute_mean=float(abs(priors[allmask]).mean()) if allmask.any() else 0.,max_decision_s=float(selections.decision_seconds.max()),overruns=int((selections.decision_seconds>2).sum()),steps_per_second=steps/max(1,time.perf_counter()-started),elapsed_seconds=time.perf_counter()-started,**diag)
            records.append(row);pd.DataFrame(records).to_csv(ROOT/'training/updates.csv',index=False);pd.DataFrame(episodes).to_csv(ROOT/'training/episodes.csv',index=False);selections.to_csv(ROOT/f'training/selections_{steps:06d}.csv.gz',index=False);dump(ROOT/'training/progress.json',row);last_checkpoint=checkpoint();print(json.dumps(clean(row)),flush=True)
            if expired(TRAIN_STOP):reason='absolute training cutoff';break
    except BaseException as error:
        reason='error';dump(ROOT/'checks/training_failure.json',dict(utc=utc(),steps=steps,error=repr(error),traceback=traceback.format_exc()));raise
    finally:
        for p in pipes:
            try:p.send(('close',))
            except Exception:pass
        for p in processes:
            p.join(timeout=15)
            if p.is_alive():p.terminate();p.join(timeout=5)
        dump(ROOT/'checks/training_finished.json',dict(utc=utc(),steps=steps,updates=updates,episodes=len(episodes),meaningful_choices=choices_total,seconds=time.perf_counter()-started,reason=reason,last_checkpoint=str(last_checkpoint),workers_stopped=all(not p.is_alive() for p in processes)))
if __name__=='__main__':
    multiprocessing.freeze_support();p=argparse.ArgumentParser();p.add_argument('--target',type=int,default=4096);p.add_argument('--workers',type=int,default=8);p.add_argument('--rollout',type=int,default=64);p.add_argument('--out',type=Path,required=True);a=p.parse_args();os.environ['AIRSPACE_TRAIN_OUT']=str(a.out.resolve());ROOT=a.out.resolve();[(ROOT/n).mkdir(parents=True,exist_ok=True) for n in ['training','checkpoints','checks']];train(target=a.target,workers=a.workers,rollout=a.rollout)

