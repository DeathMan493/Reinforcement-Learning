"""Run untouched recovery tests only after all registered training jobs finish."""
import argparse
import concurrent.futures
import csv
import ctypes
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from warehouse_marl.utils import write_json,utc_now,seed_everything
from .learn import Selector,evaluation
from .planner import environment

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/recovery_20261123'


def evaluate_one(spec):
    seed_everything(spec.get('seed') or 0,1)
    config=environment(spec['layout'],spec['agents'])
    model=None;checkpoint=None
    if spec['condition'] in ('ppo_sparse','ppo_cost','untrained','imitation_ppo','imitation_only'):
        condition='ppo_sparse' if spec['condition']=='untrained' else ('imitation_ppo' if spec['condition']=='imitation_only' else spec['condition'])
        filename='initial.pt' if spec['condition']=='untrained' else ('imitation_only.pt' if spec['condition']=='imitation_only' else 'final.pt')
        checkpoint=OUT/'training'/condition/f"seed_{spec['seed']}"/filename
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=Selector();model.load_state_dict(saved['model']);model.eval()
    folder=OUT/'evaluation'/spec['layout']/f"agents{spec['agents']}"/spec['condition']/f"seed_{spec.get('seed') or 0}"
    summary,records=evaluation(model,config,list(range(2003000000,2003000030)),mode=spec['mode'],output=folder)
    summary.update(spec)
    summary['checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None
    summary['evaluation_seed_list']=list(range(2003000000,2003000030))
    write_json(folder/'summary.json',summary)
    return summary


def subprocess_job(spec):
    log=OUT/'logs'/f"eval_{spec['layout']}_{spec['agents']}_{spec['condition']}_{spec.get('seed') or 0}.log"
    with log.open('w') as f:
        process=subprocess.run([sys.executable,'-u','-m','recovery.finalize','--one',json.dumps(spec)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if process.returncode:raise RuntimeError(f'Failed evaluation: {log}')
    folder=OUT/'evaluation'/spec['layout']/f"agents{spec['agents']}"/spec['condition']/f"seed_{spec.get('seed') or 0}"
    return json.loads((folder/'summary.json').read_text())


def aggregate(rows):
    keys=list(dict.fromkeys((r['layout'],r['agents'],r['condition']) for r in rows))
    result=[]
    for layout,n,condition in keys:
        selected=[r for r in rows if (r['layout'],r['agents'],r['condition'])==(layout,n,condition)]
        scores=[r['throughput'] for r in selected]
        result.append(dict(layout=layout,agents=n,condition=condition,n_policies=len(scores),mean=statistics.mean(scores),
            sd=statistics.stdev(scores) if len(scores)>1 else None,
            deliveries=sum(r['deliveries'] for r in selected),episodes=sum(r['episodes'] for r in selected),
            mean_per_robot=statistics.mean(scores)/n,zero_delivery_rate=statistics.mean(r['zero_delivery_rate'] for r in selected)))
    return result


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        while True:
            status=json.loads((OUT/'status.json').read_text())
            if status['status']=='failed':raise RuntimeError('Training failed; do not evaluate partial batch')
            guided=OUT/'guided_status.json'
            guide_status=json.loads(guided.read_text()) if guided.exists() else None
            if guide_status and guide_status['status']=='failed':raise RuntimeError('Guided training failed')
            if status['status']=='training_complete' and (guide_status is None or guide_status['status']=='completed'):break
            write_json(OUT/'finalization_status.json',dict(status='waiting_for_training',updated_at=utc_now()))
            time.sleep(20)
        completed=[]
        # Primary training task first; transfer/scaling is clearly secondary.
        scenarios=[('warehouse_small',2),('warehouse_small',4),('warehouse_medium',2),('warehouse_medium',4),('warehouse_large',2),('warehouse_large',4)]
        for layout,n in scenarios:
            specs=[dict(layout=layout,agents=n,condition=condition,seed=seed,mode='greedy') for condition in ['ppo_sparse','ppo_cost','untrained'] for seed in [210,211,212]]
            specs += [dict(layout=layout,agents=n,condition=condition,seed=seed,mode='greedy') for condition in ['imitation_ppo','imitation_only'] for seed in [220,221,222]]
            specs += [dict(layout=layout,agents=n,condition=mode,seed=None,mode=mode) for mode in ['random','nearest','cost']]
            write_json(OUT/'finalization_status.json',dict(status='evaluating',scenario=[layout,n],completed=len(completed),updated_at=utc_now()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for result in pool.map(subprocess_job,specs):
                    completed.append(result)
            values=aggregate(completed)
            write_json(OUT/'RECOVERY_RESULTS.json',dict(status='partial' if len(completed)<108 else 'complete',aggregate=values,per_policy=completed,
                interpretation='Planner-assisted global task-selection results; original decentralized primitive-action MARL results remain unchanged.'))
            if layout=='warehouse_small' and n==2:
                write_json(OUT/'PRIMARY_RESULTS.json',dict(status='complete',aggregate=values,per_policy=completed))
            print(json.dumps(dict(completed_scenario=[layout,n],results=values[-6:])),flush=True)
        write_json(OUT/'finalization_status.json',dict(status='completed',evaluations=len(completed),heldout_episodes=sum(r['episodes'] for r in completed),updated_at=utc_now()))
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--one')
    args=parser.parse_args()
    if args.one:print(json.dumps(evaluate_one(json.loads(args.one))),flush=True)
    else:main()
