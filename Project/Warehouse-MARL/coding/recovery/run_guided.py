"""Additional declared imitation-control experiment, registered before held-out tests."""
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from warehouse_marl.utils import write_json,utc_now

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/recovery_20261123'


def job(seed):
    log=OUT/'logs'/f'imitation_ppo_{seed}.log'
    with log.open('w') as f:
        p=subprocess.run([sys.executable,'-u','-m','recovery.guided','--seed',str(seed),'--episodes','500',
            '--output',str(OUT/'training/imitation_ppo'/f'seed_{seed}')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    return dict(seed=seed,exit_code=p.returncode,log=str(log))


def main():
    if (OUT/'GUIDED_PLAN.json').exists():raise FileExistsError('Never overwrite guided registration')
    files=[ROOT/'recovery/guided.py',ROOT/'recovery/run_guided.py',ROOT/'recovery/finalize.py']
    plan=dict(created_at=utc_now(),reason='Validation of unguided planner-assisted PPO showed inconsistent task selection; test an explicit expert warm start and imitation regularizer before any recovery final test is observed',
        condition='nearest-shelf imitation plus PPO',training_seeds=[220,221,222],
        pretraining_episodes=20,ppo_episodes=500,steps_per_policy=520000,total_steps=1560000,
        teacher='nearest unreserved requested shelf by Manhattan distance; labels generated on training states only',
        pretraining_behavior='random task selection with same planner; 20 training episodes; 100 supervised epochs',
        online_imitation_weight=1.,primary_checkpoint='fixed final, not best validation',
        required_controls=['nearest heuristic','imitation-only checkpoint','random task selector','untrained neural selector','unguided PPO','cost-regularized PPO'],
        evaluation='same untouched seed list and full evaluation protocol in PLAN.json',
        disclosure='Hybrid imitation plus reinforcement learning and explicit planner. Any performance gain cannot be attributed to PPO alone.',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    write_json(OUT/'GUIDED_PLAN.json',plan)
    for p in files:(OUT/'source'/p.name).write_bytes(p.read_bytes())
    write_json(OUT/'guided_status.json',dict(status='running',completed=[]))
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for r in pool.map(job,[220,221,222]):
            results.append(r);write_json(OUT/'guided_status.json',dict(status='running',completed=results));print(json.dumps(r),flush=True)
    write_json(OUT/'guided_status.json',dict(status='completed' if all(r['exit_code']==0 for r in results) else 'failed',completed=results))


if __name__=='__main__':main()
