"""Registered recovery batch, separate from all frozen historical experiments."""
import concurrent.futures
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from warehouse_marl.utils import write_json,utc_now

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/recovery_20261123'


def job(spec):
    folder=OUT/'training'/spec['condition']/f"seed_{spec['seed']}"
    log=OUT/'logs'/f"{spec['condition']}_{spec['seed']}.log"
    command=[sys.executable,'-u','-m','recovery.learn','--seed',str(spec['seed']),
        '--penalty',str(spec['penalty']),'--episodes','500','--output',str(folder)]
    with log.open('w',encoding='utf-8') as f:
        process=subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    return dict(**spec,exit_code=process.returncode,output=str(folder),log=str(log))


def main():
    if OUT.exists():raise FileExistsError('Never overwrite recovery results')
    OUT.mkdir(parents=True);(OUT/'logs').mkdir();(OUT/'source').mkdir()
    specs=[dict(condition=condition,penalty=penalty,seed=seed) for condition,penalty in [('ppo_sparse',0.),('ppo_cost',.25)] for seed in [210,211,212]]
    files=list((ROOT/'recovery').glob('*.py'))
    source={}
    for path in files:
        (OUT/'source'/path.name).write_bytes(path.read_bytes());source[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    plan=dict(created_at=utc_now(),status='registered before recovery training and final tests',
        change='Planner-assisted centralized task assignment; not original decentralized primitive-action MAPPO',
        navigation='Same explicit A* plus task reservations and shelf return for every selector',
        observations='Global requested shelf, robot and path-cost features at execution',
        conditions=specs,training_layout='warehouse_small',training_agents=2,training_radius=2,
        episodes_per_run=500,steps_per_run=500000,total_training_steps=3000000,
        validation_seeds=list(range(1003010000,1003010005)),
        primary_test_seeds=list(range(2003000000,2003000030)),
        secondary_layout_protocol='Evaluate fixed policies without retraining on 3 warehouse layouts × 2/4 robots; radius has no effect on privileged dispatcher features, so do not duplicate equivalent runs as independent evidence',
        baseline_selectors=['random task choice','nearest shelf by Manhattan distance','minimum estimated roundtrip cost'],
        reporting='Primary greedy fixed final policies; all seeds/conditions retained; sampled mode secondary if evaluated; actual deliveries only',
        limitations=['Global information and planner-controlled primitive actions change original contract','Different training budget; no isolated algorithm attribution against historical policies','Assignment-cost penalty modifies training objective; raw deliveries remain evaluation metric'],
        source_sha256=source,references={'options':'https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf','ppo':'https://arxiv.org/abs/1707.06347'})
    write_json(OUT/'PLAN.json',plan)
    write_json(OUT/'status.json',dict(status='running',started_at=utc_now(),completed=[]))
    results=[];start=time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(job,s) for s in specs]
        for f in concurrent.futures.as_completed(futures):
            r=f.result();results.append(r)
            write_json(OUT/'status.json',dict(status='running',completed=results,seconds=time.perf_counter()-start))
            print(json.dumps(r),flush=True)
    write_json(OUT/'status.json',dict(status='training_complete' if all(r['exit_code']==0 for r in results) else 'failed',completed=results,seconds=time.perf_counter()-start))
    print('RECOVERY TRAINING BATCH ENDED',flush=True)


if __name__=='__main__':main()
