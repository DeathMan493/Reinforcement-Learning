"""Replay a predeclared policy and seed; never choose a successful episode."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from warehouse_marl.rendering import render_frame
from warehouse_marl.utils import seed_everything, write_json
from .dispatch import Dispatch
from .learn import Selector
from .planner import environment

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/recovery_20261123'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=OUT/'training/imitation_ppo/seed_220/final.pt')
    parser.add_argument('--output',type=Path,default=ROOT.parent/'documentation/recovery_results/demo')
    parser.add_argument('--seed',type=int,default=2110000000)
    parser.add_argument('--layout',choices=['warehouse_small','warehouse_medium','warehouse_large'],default='warehouse_small')
    parser.add_argument('--agents',type=int,choices=[2,4],default=2)
    args=parser.parse_args()
    checkpoint=args.checkpoint;destination=args.output
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    policy_seed=saved['config']['seed'];condition=checkpoint.parent.parent.name
    seed_everything(policy_seed,1)
    if (destination/'summary.json').exists():raise FileExistsError('Completed replay already exists')
    destination.mkdir(parents=True,exist_ok=True)
    model=Selector();model.load_state_dict(saved['model']);model.eval()
    d=Dispatch(environment(args.layout,args.agents));obs,mask=d.reset(args.seed)
    label=f'{condition}: task selector | explicit A* navigation'
    frames=[];trace=[];decisions=[]
    one_step=d.control.one_step
    def recorded_step():
        transition,completed,actions=one_step()
        trace.append(dict(step=d.env.elapsed_steps,deliveries=transition.deliveries,
            total_deliveries=d.env.episode_deliveries,actions=actions.tolist(),
            robots=[dict(x=int(a.x),y=int(a.y),direction=int(a.dir.value),loaded=a.carrying_shelf is not None) for a in d.env.raw.agents]))
        if d.env.elapsed_steps%4==0 or transition.deliveries:
            frames.append(Image.fromarray(render_frame(d.env,label)))
        return transition,completed,actions
    d.control.one_step=recorded_step
    try:
        initial=Image.fromarray(render_frame(d.env,label))
        initial.save(destination/'initial.png');frames.append(initial)
        while not d.env.finished:
            with torch.no_grad():
                dist,_=model(torch.from_numpy(obs),torch.from_numpy(mask));action=int(dist.probs.argmax())
            decisions.append(dict(step=d.env.elapsed_steps,robot=d.i,selected_shelf=d.options[action].id,action=action,probabilities=dist.probs.tolist()))
            obs,mask,_,_,_=d.step(action)
        frames[-1].save(destination/'final.png')
        frames[0].save(destination/'warehouse_replay.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,optimize=False)
        write_json(destination/'trace.json',trace)
        write_json(destination/'decisions.json',decisions)
        write_json(destination/'summary.json',dict(condition=condition,policy_seed=policy_seed,episode_seed=args.seed,
            seed_rule='Default demo episode seed declared before inspecting recovery final results; never chosen for successful behavior. Additional CLI seeds are user-specified illustrations.',
            layout=args.layout,agents=args.agents,
            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),steps=d.env.elapsed_steps,
            deliveries=d.env.episode_deliveries,pickups=d.control.pickups,unloads=d.control.unloads,
            distinction='Learned global task selection with explicit global A* navigation; not learned primitive-action MAPPO',
            purpose='Illustrative replay only; not a substitute for the 30-episode heldout evaluations'))
        print(json.dumps(dict(destination=str(destination),deliveries=d.env.episode_deliveries)),flush=True)
    finally:d.close()


if __name__=='__main__':main()
