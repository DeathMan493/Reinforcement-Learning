"""Explicit nearest-shelf imitation warm start plus PPO, not unassisted RL.

Teacher labels are generated only on training states. The deployed selector is
the neural policy; the identical low-level planner remains part of every method.
The imitation-only checkpoint is retained to expose the teacher contribution.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from warehouse_marl.utils import seed_everything,write_json,append_csv
from .dispatch import Dispatch
from .planner import environment
from .learn import Selector,evaluation


def update(model,opt,rows,rng,bc_weight=1.):
    x=torch.tensor(np.stack([r['x'] for r in rows]));mask=torch.tensor(np.stack([r['mask'] for r in rows]))
    teacher=x[:,:,4].masked_fill(~mask,1e9).argmin(-1)
    actions=torch.tensor([r['action'] for r in rows]);old=torch.tensor([r['log'] for r in rows])
    ret=torch.tensor([r['return'] for r in rows],dtype=torch.float32)
    adv=torch.tensor([r['adv'] for r in rows],dtype=torch.float32)
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
    lossval=0.
    for _ in range(8):
        ids=rng.permutation(len(rows))
        for start in range(0,len(rows),256):
            idx=ids[start:start+256];dist,value=model(x[idx],mask[idx])
            ratio=(dist.log_prob(actions[idx])-old[idx]).exp()
            pg=-torch.minimum(ratio*adv[idx],ratio.clamp(.8,1.2)*adv[idx]).mean()
            bc=-dist.log_prob(teacher[idx]).mean()
            loss=pg+.25*((value-ret[idx])**2).mean()-.01*dist.entropy().mean()+bc_weight*bc
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step();lossval=float(loss.detach())
    return lossval


def train(seed,episodes,output):
    seed_everything(seed,1);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(seed+19200);model=Selector();opt=torch.optim.Adam(model.parameters(),lr=.0003,eps=1e-5)
    config=environment();d=Dispatch(config)
    settings=dict(seed=seed,condition='imitation_ppo',teacher='nearest unreserved requested shelf by Manhattan distance',
        teacher_access='training only; neural actor selects at evaluation',pretraining_episodes=20,ppo_episodes=episodes,
        total_environment_steps=(20+episodes)*1000,pretrain_epochs=100,imitation_regularizer=1.,
        features='global task costs and robot features',navigation='same explicit global A* and reservations',
        limitation='Not pure reinforcement learning; teacher and low-level planner contributions require separate baselines')
    write_json(out/'config.json',settings);start=time.perf_counter()
    torch.save({'model':model.state_dict(),'config':settings},out/'untrained.pt')
    data=[]
    try:
      for ep in range(20):
        obs,mask=d.reset(seed*1000000+800000+ep)
        while not d.env.finished:
            data.append((obs.copy(),mask.copy()))
            obs,mask,_,_,_=d.step(int(rng.choice(np.flatnonzero(mask))))
      x=torch.tensor(np.stack([v[0] for v in data]));mask=torch.tensor(np.stack([v[1] for v in data]))
      labels=x[:,:,4].masked_fill(~mask,1e9).argmin(-1)
      for epoch in range(100):
        ids=rng.permutation(len(data))
        for st in range(0,len(data),256):
            idx=ids[st:st+256];dist,_=model(x[idx],mask[idx]);loss=-dist.log_prob(labels[idx]).mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.actor.parameters(),1.);opt.step()
      torch.save({'model':model.state_dict(),'config':settings},out/'imitation_only.pt')
      val,_=evaluation(model,config,list(range(1003010000,1003010005)))
      append_csv(out/'validation.csv',dict(episode=0,steps=20000,throughput=val['throughput'],zero=val['zero_delivery_rate']))
      print(json.dumps(dict(seed=seed,stage='imitation_only',validation=val['throughput'],samples=len(data))),flush=True)
      batch=[]
      for ep in range(episodes):
        obs,mask=d.reset(seed*1000000+ep);trajectory=[]
        while not d.env.finished:
            with torch.no_grad():dist,value=model(torch.from_numpy(obs),torch.from_numpy(mask));a=dist.sample();log=dist.log_prob(a)
            nx,nm,reward,done,info=d.step(int(a))
            trajectory.append(dict(x=obs.copy(),mask=mask.copy(),action=int(a),log=float(log),value=float(value),reward=reward,discount=.999**info['duration']))
            obs,mask=nx,nm
        carry=0.;nextv=0.
        for row in reversed(trajectory):
            delta=row['reward']+row['discount']*nextv-row['value'];carry=delta+row['discount']*.95*carry
            row['adv']=carry;row['return']=carry+row['value'];nextv=row['value']
        batch.extend(trajectory)
        loss=update(model,opt,batch,rng) if (ep+1)%8==0 or ep+1==episodes else None
        if loss is not None:batch=[]
        append_csv(out/'training.csv',dict(episode=ep+1,steps=20000+(ep+1)*1000,deliveries=d.env.episode_deliveries,loss=loss,wall_seconds=time.perf_counter()-start))
        if (ep+1)%50==0 or ep+1==episodes:
            torch.save({'model':model.state_dict(),'config':settings,'episode':ep+1},out/f'policy_{ep+1:04d}.pt')
            val,_=evaluation(model,config,list(range(1003010000,1003010005)))
            append_csv(out/'validation.csv',dict(episode=ep+1,steps=20000+(ep+1)*1000,throughput=val['throughput'],zero=val['zero_delivery_rate']))
            print(json.dumps(dict(seed=seed,episode=ep+1,validation=val['throughput'],zero=val['zero_delivery_rate'])),flush=True)
      torch.save({'model':model.state_dict(),'config':settings},out/'final.pt')
      write_json(out/'status.json',dict(status='completed',steps=(episodes+20)*1000,wall_seconds=time.perf_counter()-start))
    finally:d.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--episodes',type=int,default=500);p.add_argument('--output',required=True)
    a=p.parse_args();train(a.seed,a.episodes,a.output)
