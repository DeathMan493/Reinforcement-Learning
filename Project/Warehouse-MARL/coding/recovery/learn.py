"""Shared PPO task selection with an explicit common navigation planner."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from warehouse_marl.utils import write_json,append_csv,seed_everything
from .planner import environment
from .dispatch import Dispatch


class Selector(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(12,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.critic=nn.Sequential(nn.Linear(52,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        for m in self.modules():
            if isinstance(m,nn.Linear):nn.init.orthogonal_(m.weight,gain=2**.5);nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)

    def forward(self,x,mask):
        logits=self.actor(x).squeeze(-1).masked_fill(~mask,-1e9)
        state=torch.cat([x.flatten(start_dim=-2),mask.to(x.dtype)],dim=-1)
        return Categorical(logits=logits),self.critic(state).squeeze(-1)


def evaluation(model,config,seeds,mode='greedy',output=None):
    records=[];rng=np.random.default_rng(int(seeds[0])+317)
    d=Dispatch(config)
    try:
      for seed in seeds:
        obs,mask=d.reset(seed)
        while not d.env.finished:
            if model is None:
                valid=np.flatnonzero(mask)
                if mode=='random':action=int(rng.choice(valid))
                elif mode=='nearest':action=int(valid[np.argmin(obs[valid,4])])
                elif mode=='cost':action=int(valid[np.argmin(obs[valid,6])])
                else:raise ValueError(mode)
            else:
                with torch.no_grad():
                    dist,_=model(torch.from_numpy(obs),torch.from_numpy(mask))
                    action=int(dist.probs.argmax()) if mode=='greedy' else int(rng.choice(4,p=dist.probs.numpy().astype(float)/dist.probs.numpy().sum()))
            obs,mask,_,_,_=d.step(action)
        c=d.control
        records.append(dict(seed=int(seed),steps=d.env.elapsed_steps,deliveries=d.env.episode_deliveries,
            throughput=1000*d.env.episode_deliveries/d.env.elapsed_steps,assignments=d.assignments,
            pickups=c.pickups,unloads=c.unloads,forward_attempts=c.forwards,blocked_forward_moves=c.blocked))
    finally:d.close()
    steps=sum(r['steps'] for r in records);deliveries=sum(r['deliveries'] for r in records)
    summary=dict(episodes=len(records),total_steps=steps,deliveries=deliveries,throughput=1000*deliveries/steps,
        throughput_per_robot=1000*deliveries/steps/config.n_agents,zero_delivery_rate=np.mean([r['deliveries']==0 for r in records]).item(),
        blocked_forward_rate=sum(r['blocked_forward_moves'] for r in records)/max(1,sum(r['forward_attempts'] for r in records)),
        mode=mode,information='global task features and global map planner at execution',
        limitations='Planner-assisted task allocation, not learned primitive navigation or decentralized MAPPO')
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
        write_json(output/'summary.json',summary)
        with (output/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    return summary,records


def update(model,optimizer,rows,rng):
    x=torch.tensor(np.stack([r['x'] for r in rows]));mask=torch.tensor(np.stack([r['mask'] for r in rows]))
    actions=torch.tensor([r['action'] for r in rows]);old=torch.tensor([r['log'] for r in rows])
    returns=torch.tensor([r['return'] for r in rows],dtype=torch.float32)
    adv=torch.tensor([r['adv'] for r in rows],dtype=torch.float32)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    metrics=[]
    for epoch in range(8):
        order=rng.permutation(len(rows))
        for start in range(0,len(rows),256):
            idx=order[start:start+256]
            dist,value=model(x[idx],mask[idx]);ratio=(dist.log_prob(actions[idx])-old[idx]).exp()
            pl=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
            vl=.5*((value-returns[idx])**2).mean()
            loss=pl+.5*vl-.01*dist.entropy().mean()
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            metrics.append(float(loss.detach()))
    return float(np.mean(metrics))


def train(seed,penalty,episodes,output):
    seed_everything(seed,1);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    config=environment();model=Selector();opt=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
    rng=np.random.default_rng(seed+9000);d=Dispatch(config,penalty)
    settings=dict(seed=seed,penalty=penalty,episodes=episodes,training_joint_steps=episodes*1000,
        learner='shared PPO task selector',execution='explicit global A* planner and reservations',
        information='global candidate and robot features; changes historical local observation contract',
        objective='sum delivery rewards minus assignment_penalty times normalized estimated roundtrip distance',
        discount_per_joint_step=.999,gae_lambda_per_decision=.95,ppo_epochs=8,clip=.2,
        entropy_coefficient=.01,lr=.0003,training_seed_base=seed*1000000,
        validation_seed_base=1003010000,final_policy_rule='fixed final checkpoint; no test-based selection')
    write_json(out/'config.json',settings)
    started=time.perf_counter();batch=[]
    torch.save({'model':model.state_dict(),'config':settings},out/'initial.pt')
    initial,_=evaluation(model,config,list(range(1003010000,1003010005)))
    append_csv(out/'validation.csv',dict(episode=0,steps=0,**{k:initial[k] for k in ['throughput','zero_delivery_rate']}))
    try:
      for ep in range(episodes):
        obs,mask=d.reset(seed*1000000+ep);trajectory=[]
        while not d.env.finished:
            with torch.no_grad():
                dist,value=model(torch.from_numpy(obs),torch.from_numpy(mask));a=dist.sample();lp=dist.log_prob(a)
            nx,nm,reward,done,info=d.step(int(a))
            trajectory.append(dict(x=obs.copy(),mask=mask.copy(),action=int(a),log=float(lp),value=float(value),reward=reward,
                discount=.999**info['duration'],duration=info['duration']))
            obs,mask=nx,nm
        carry=0.;nextvalue=0.
        for r in reversed(trajectory):
            delta=r['reward']+r['discount']*nextvalue-r['value']
            carry=delta+r['discount']*.95*carry
            r['adv']=carry;r['return']=carry+r['value'];nextvalue=r['value']
        batch.extend(trajectory)
        loss=update(model,opt,batch,rng) if (ep+1)%8==0 or ep+1==episodes else None
        if loss is not None:batch=[]
        append_csv(out/'training.csv',dict(episode=ep+1,steps=(ep+1)*1000,deliveries=d.env.episode_deliveries,
            assignments=d.assignments,training_reward=sum(r['reward'] for r in trajectory),loss=loss,wall_seconds=time.perf_counter()-started))
        if (ep+1)%50==0 or ep+1==episodes:
            torch.save({'model':model.state_dict(),'config':settings,'episode':ep+1},out/f'policy_{ep+1:04d}.pt')
            val,_=evaluation(model,config,list(range(1003010000,1003010005)))
            append_csv(out/'validation.csv',dict(episode=ep+1,steps=(ep+1)*1000,**{k:val[k] for k in ['throughput','zero_delivery_rate']}))
            print(json.dumps(dict(seed=seed,penalty=penalty,episode=ep+1,validation=val['throughput'],zero=val['zero_delivery_rate'],seconds=round(time.perf_counter()-started))),flush=True)
      torch.save({'model':model.state_dict(),'config':settings,'episode':episodes},out/'final.pt')
      write_json(out/'status.json',dict(status='completed',episodes=episodes,steps=episodes*1000,seconds=time.perf_counter()-started,
          checkpoint_sha256=hashlib.sha256((out/'final.pt').read_bytes()).hexdigest()))
    finally:d.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--penalty',type=float,default=0)
    p.add_argument('--episodes',type=int,default=500);p.add_argument('--output',required=True)
    a=p.parse_args();train(a.seed,a.penalty,a.episodes,a.output)
