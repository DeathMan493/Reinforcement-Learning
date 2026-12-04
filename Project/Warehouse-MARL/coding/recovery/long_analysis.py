"""Audit and package the staged PPO study, including failures or plateaus."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import time
import zipfile
from pathlib import Path

from warehouse_marl.utils import utc_now, write_json

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/long_ppo_small_20261123'
DEST=ROOT.parent/'documentation/long_ppo_small'


def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))


def reconcile(folder,seeds,checkpoint=None):
    records=read_csv(folder/'episodes.csv')
    assert [int(r['seed']) for r in records]==seeds
    assert all(int(r['steps'])==1000 for r in records)
    summary=json.loads((folder/'summary.json').read_text())
    deliveries=sum(int(r['deliveries']) for r in records)
    steps=sum(int(r['steps']) for r in records)
    q=1000*deliveries/steps
    zero=sum(int(r['deliveries'])==0 for r in records)/len(records)
    assert summary['deliveries']==deliveries and summary['total_steps']==steps
    assert math.isclose(summary['throughput'],q,abs_tol=1e-10)
    assert math.isclose(summary['zero_delivery_rate'],zero,abs_tol=1e-10)
    blocked=sum(int(r['blocked_forward_moves']) for r in records)/max(1,sum(int(r['forward_attempts']) for r in records))
    assert math.isclose(summary['blocked_forward_rate'],blocked,abs_tol=1e-10)
    if checkpoint:
        assert summary['checkpoint_sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return summary


def main(wait=False):
    while True:
        status=json.loads((RUN/'status.json').read_text())
        if status['status'] in ['completed','stopped_after_pilot']:break
        if status['status']=='failed':raise RuntimeError(status)
        if not wait:raise RuntimeError('Study still running; use --wait')
        time.sleep(20)
    plan=json.loads((RUN/'PLAN.json').read_text())
    for name,expected in plan['source_sha256'].items():
        assert hashlib.sha256((RUN/'source'/name).read_bytes()).hexdigest()==expected
        assert hashlib.sha256((ROOT/'recovery'/name).read_bytes()).hexdigest()==expected
    last=status['episode'];seeds=plan['training_seeds'];val_seeds=plan['validation_seed_list']
    history=json.loads((RUN/'history.json').read_text())['history']
    assert [r['episode'] for r in history]==list(range(0,last+1,1000))
    for seed in seeds:
        training=read_csv(RUN/'training'/f'seed_{seed}'/'training.csv')
        assert [int(r['episode']) for r in training]==list(range(1,last+1))
        assert int(training[-1]['steps'])==last*1000
        assert all(math.isfinite(float(r['loss'])) for r in training if r['loss'])
    for row in history:
        checks=[]
        for seed in seeds:
            folder=RUN/'training'/f'seed_{seed}'
            checks.append(reconcile(folder/'validation'/f"episode_{row['episode']:04d}",val_seeds,
                folder/f"checkpoint_{row['episode']:04d}.pt"))
        assert math.isclose(row['mean'],statistics.mean(r['throughput'] for r in checks),abs_tol=1e-10)
        assert math.isclose(row['sd'],statistics.stdev(r['throughput'] for r in checks),abs_tol=1e-10)
    for mode in ['random','nearest','cost']:reconcile(RUN/'validation_controls'/mode,val_seeds)
    tests=[]
    if status['status']=='completed':
        selected=status['selected_episode']
        for label,episode in [('initial',0),('selected_validation',selected)]+([('fixed_final',5000)] if selected!=5000 else []):
            checks=[]
            for seed in seeds:
                folder=RUN/'final_test'/label/f'seed_{seed}'
                checks.append(reconcile(folder,plan['final_test_seed_list'],RUN/'training'/f'seed_{seed}'/f'checkpoint_{episode:04d}.pt'))
            tests.append(dict(condition=label,checkpoint_episode=episode,policies=3,episodes=150,
                mean=statistics.mean(r['throughput'] for r in checks),sd=statistics.stdev(r['throughput'] for r in checks),
                zero_delivery_rate=statistics.mean(r['zero_delivery_rate'] for r in checks),
                deliveries=sum(r['deliveries'] for r in checks)))
        for mode in ['random','nearest','cost']:
            r=reconcile(RUN/'test_controls'/mode,plan['final_test_seed_list'])
            tests.append(dict(condition=mode,checkpoint_episode=None,policies=1,episodes=50,
                mean=r['throughput'],sd=None,zero_delivery_rate=r['zero_delivery_rate'],deliveries=r['deliveries']))
    DEST.mkdir(parents=True,exist_ok=True)
    write_json(DEST/'FINAL_RESULTS.json',dict(status=status,validation=history,test=tests,
        scope='Small warehouse / two robots only. Learned PPO shelf-task selection + explicit A* navigation. Fresh test list after validation-only checkpoint selection.'))
    lines=['# Longer PPO training: final experiment record','',
        f"Status: **{status['status']}**. Completed {last:,} episodes per policy across three seeds, or {last*3000:,} training joint steps in total.",'',
        'Small 14 × 16 warehouse, two robots, four active requests, 1,000 steps per episode. Same continuous-replenishment task. PPO learns shelf assignments; navigation remains explicit A*.','',
        '## Validation learning curve','',
        '| Training episodes per policy | Deliveries / 1,000 joint steps ± seed SD | Zero-delivery episodes |',
        '|---:|---:|---:|']
    for r in history:lines.append(f"| {r['episode']:,} | {r['mean']:.2f} ± {r['sd']:.2f} | {100*r['zero_delivery_rate']:.1f}% |")
    lines+=['','Every row uses the same 30 validation episodes per policy. These are validation measurements, not independent final-test results. The SD describes differences across three policy-seed means; it is not a confidence interval.','']
    initial=history[0]['mean'];final=history[-1]['mean']
    lines.append(f'Validation change from initialization to the last checkpoint: {final-initial:+.2f} deliveries / 1,000 steps ({100*(final/initial-1):+.1f}%).')
    if len(history)>2:
        lines.append(f"Change from episode 1,000 to {last:,}: {final-history[1]['mean']:+.2f}. Longer training is not assumed to improve every checkpoint.")
    if tests:
        lines+=['','## Fresh final-test evaluation','',
            'Checkpoint selection used validation only. The initial, selected and fixed-final policies share the same 50 newly reserved test episodes; controls use the same episodes. Where validation selected episode 5,000, selected and fixed-final are the same checkpoint and evaluated once.','',
            '| Condition | Checkpoint episode | Deliveries / 1,000 steps ± seed SD | Zero-delivery episodes |',
            '|---|---:|---:|---:|']
        for r in tests:
            sd=f" ± {r['sd']:.2f}" if r['sd'] is not None else ''
            lines.append(f"| {r['condition']} | {r['checkpoint_episode'] if r['checkpoint_episode'] is not None else '—'} | {r['mean']:.2f}{sd} | {100*r['zero_delivery_rate']:.1f}% |")
    else:
        lines+=['','The predeclared episode-1,000 gate did not pass. Training stopped at the pilot boundary; no fresh final-test set was consumed. See EPISODE_1000_DECISION.json for all criteria and actual values.']
    lines+=['','## Interpretation','',
        '- Throughput is actual verified deliveries per 1,000 simultaneous team steps. At least one delivery is not full completion of a finite batch.',
        '- Algorithm selection was informed by earlier recovery results. Those earlier tests are development evidence for this follow-up; this follow-up uses new validation and final-test seeds.',
        '- Do not compare an old 500-episode test score directly against this validation curve: the episode seeds and policy initializations differ.',
        '- All measured increases, plateaus and decreases are retained. No smoothing or checkpoint omission is used to manufacture monotonic improvement.',
        '- Higher delivery output from the hybrid system does not establish learned primitive navigation or a repaired original MAPPO policy.','']
    (DEST/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    hashes={str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN.rglob('episodes.csv')}
    write_json(DEST/'AUDIT.json',dict(status='passed',checked_at=utc_now(),training_episodes_per_policy=last,
        checks=['source snapshots','contiguous training episodes and finite losses','all validation episode seed lists','raw delivery and blocked-rate recomputation','checkpoint hashes','validation mean and SD','fresh final-test list'],episode_files_sha256=hashes))
    for name in ['PLAN.json','EPISODE_1000_DECISION.json','history.json','status.json']:
        shutil.copy2(RUN/name,DEST/name)
    # Include all compact evidence while keeping model files in the coding folder.
    evidence=DEST/'raw_evidence'
    for p in RUN.rglob('*'):
        if p.is_file() and p.suffix in ['.csv','.json','.py','.log']:
            target=evidence/p.relative_to(RUN);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    archive=DEST.parent/'Warehouse_Long_PPO_Small_Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zipped:
        for p in sorted(DEST.rglob('*')):
            if p.is_file():zipped.write(p,p.relative_to(DEST.parent))
    print(json.dumps(dict(status='audited',archive=str(archive),validation=[(r['episode'],r['mean']) for r in history],test=tests)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--wait',action='store_true')
    main(parser.parse_args().wait)
