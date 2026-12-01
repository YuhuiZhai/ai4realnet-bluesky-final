"""Permutation-equivariant candidate scorer and masked categorical PPO heads."""
import r27_boot
from r27_boot import *
import numpy as np,torch
from torch import nn
from torch.distributions import Categorical
from controller_r27 import GLOBAL_SIZE,CANDIDATE_SIZE
torch.set_num_threads(1)
VALUE_SCALE=10.

class CandidatePolicy(nn.Module):
    def __init__(self,residual=True):
        super().__init__();self.residual=residual
        self.state=nn.Sequential(nn.Linear(GLOBAL_SIZE,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh())
        self.candidate=nn.Sequential(nn.Linear(CANDIDATE_SIZE,64),nn.Tanh())
        self.actor=nn.Sequential(nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        self.critic=nn.Sequential(nn.Linear(129,64),nn.Tanh(),nn.Linear(64,1))
        for layer in self.modules():
            if isinstance(layer,nn.Linear):nn.init.orthogonal_(layer.weight,np.sqrt(2));nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.actor[-1].weight);nn.init.zeros_(self.actor[-1].bias);nn.init.orthogonal_(self.critic[-1].weight,1.)
    def forward(self,obs):
        state=self.state(obs['global_state']);candidate=self.candidate(obs['candidates']);mask=obs['mask'].bool();count=mask.sum(-1);mean=(candidate*mask[...,None]).sum(1)/count.clamp_min(1)[...,None]
        residual=self.actor(torch.cat([state[:,None].expand(-1,K,-1),candidate],-1)).squeeze(-1);prior=obs['prior'] if self.residual else torch.zeros_like(residual);logits=prior+residual
        effective=mask.clone();effective[count==0,0]=True;masked=logits.masked_fill(~effective,-1e9);dist=Categorical(logits=masked);value=VALUE_SCALE*self.critic(torch.cat([state,mean,count[:,None]/K],-1)).squeeze(-1)
        return dist,value,residual,prior,count
    @torch.no_grad()
    def act(self,obs,deterministic=False):
        distribution,value,residual,prior,count=self(obs);actions=distribution.logits.argmax(-1) if deterministic else distribution.sample();log_prob=distribution.log_prob(actions)
        return dict(actions=actions,log_probs=log_prob,values=value,entropy=distribution.entropy(),residual=residual,prior=prior,probabilities=distribution.probs,choice=count>1,counts=count)

def tensors(obs):return {k:torch.as_tensor(np.asarray(v),dtype=torch.bool if k=='mask' else torch.float32) for k,v in obs.items()}
def batch(observations):return {k:np.stack([o[k] for o in observations]) for k in observations[0]}
def save_policy(path,model,optimizer=None,**metadata):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(dict(model=model.state_dict(),residual=model.residual,optimizer=optimizer.state_dict() if optimizer else None,metadata=dict(value_scale=VALUE_SCALE,**metadata)),tmp);tmp.replace(path)
def load_policy(path):
    record=torch.load(path,map_location='cpu',weights_only=False);model=CandidatePolicy(record['residual']);model.load_state_dict(record['model']);model.eval();return model,record

def gae(rewards,values,dones,last_values,gamma=.99,lam=.95):
    result=np.zeros_like(rewards,np.float32);carry=np.zeros(rewards.shape[1],np.float32)
    for t in reversed(range(len(rewards))):
        following=last_values if t==len(rewards)-1 else values[t+1];alive=1-dones[t];delta=rewards[t]+gamma*following*alive-values[t];carry=delta+gamma*lam*alive*carry;result[t]=carry
    return result,result+values
