"""Registered small-warehouse PPO study: 1k gate, up to 5k episodes."""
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

from warehouse_marl.utils import append_csv, utc_now, write_json
from .long_training import VALIDATION_SEEDS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/long_ppo_small_20261123'
SEEDS=[310,311,312]
TEST_SEEDS=list(range(2030000000,2030000050))


def command_job(command,log):
    with log.open('w') as f:
        result=subprocess.run([sys.executable,'-u',*command],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Worker failed: {log}')


def training_job(seed,target):
    command=['-m','recovery.long_training','--seed',str(seed),'--target',str(target),
             '--output',str(OUT/'training'/f'seed_{seed}')]
    if target>1000:command.append('--resume')
    command_job(command,OUT/'logs'/f'train_seed{seed}_to{target}.log')
    return seed


def heuristic_job(mode,phase='validation_controls'):
    start=VALIDATION_SEEDS[0] if phase=='validation_controls' else TEST_SEEDS[0]
    count=len(VALIDATION_SEEDS) if phase=='validation_controls' else len(TEST_SEEDS)
    command_job(['-m','recovery.evaluate','--heuristic',mode,'--seed-start',str(start),
                 '--episodes',str(count),'--output',str(OUT/phase/mode)],OUT/'logs'/f'{phase}_{mode}.log')
    return mode


def stage_summary(episode):
    values=[]
    for seed in SEEDS:
        folder=OUT/'training'/f'seed_{seed}'/'validation'/f'episode_{episode:04d}'
        value=json.loads((folder/'summary.json').read_text());value['policy_seed']=seed;values.append(value)
    scores=[r['throughput'] for r in values]
    return dict(episode=episode,steps_per_policy=episode*1000,mean=statistics.mean(scores),
        sd=statistics.stdev(scores),zero_delivery_rate=statistics.mean(r['zero_delivery_rate'] for r in values),
        per_policy=values)


def publish(history,controls,decision=None):
    folder=ROOT.parent/'documentation/long_ppo_small';folder.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'history.json',dict(history=history,controls=controls,decision=decision))
    write_json(folder/'validation_history.json',dict(history=history,controls=controls,decision=decision))
    with (folder/'learning_curve.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['episode','steps_per_policy','mean','sd','zero_delivery_rate'])
        writer.writeheader();writer.writerows({k:r[k] for k in writer.fieldnames} for r in history)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5.5))
    xs=[r['episode'] for r in history];ys=[r['mean'] for r in history];sd=[r['sd'] for r in history]
    ax.plot(xs,ys,'o-',color='#2457c5',label='PPO: mean of 3 policy seeds')
    ax.fill_between(xs,[a-b for a,b in zip(ys,sd)],[a+b for a,b in zip(ys,sd)],alpha=.15,color='#2457c5',label='±1 SD across policy seeds')
    for mode,color in [('random','#777777'),('nearest','#dd8d20'),('cost','#399478')]:
        ax.axhline(controls[mode]['throughput'],label=f'{mode} task control + same A*',color=color,linestyle='--')
    ax.set(xlabel='Training episodes per policy (1,000 simulator steps each)',
           ylabel='Validation deliveries / 1,000 joint steps',title='Small warehouse, 2 robots: longer PPO training')
    ax.grid(alpha=.2);ax.legend(fontsize=9);fig.tight_layout(rect=(0,.06,1,1))
    fig.text(.08,.025,'Same 30 validation episodes at every checkpoint. Global learned task selection + explicit A* navigation.',fontsize=9)
    fig.savefig(folder/'validation_learning_curve.png',dpi=180);plt.close(fig)
    lines=['# Small-warehouse PPO training extension','',
        'Fresh training, three independent seeds (310–312), small 14 × 16 warehouse, two robots, four active requests and 1,000 steps per episode. Continuous replenishment is unchanged. PPO selects tasks; A* controls navigation. This is not primitive-action MAPPO.','',
        'Each checkpoint is evaluated greedily on the same 30 fresh validation episodes, with no learning. Mean ± sample SD is across policy seeds. This is a validation learning curve, not an unseen final-test curve.','',
        '| Episodes per policy | Training steps per policy | Validation throughput ± SD | Zero-delivery rate |',
        '|---:|---:|---:|---:|']
    for r in history:lines.append(f"| {r['episode']} | {r['steps_per_policy']:,} | {r['mean']:.2f} ± {r['sd']:.2f} | {100*r['zero_delivery_rate']:.1f}% |")
    lines+=['','Throughput means actual deliveries per 1,000 joint steps. Zero-delivery rate is not full-task completion rate. Training curves may plateau or decline; all checkpoints are retained.','',
        '## Matched validation controls','']
    for mode in ['random','nearest','cost']:lines.append(f"- {mode}: {controls[mode]['throughput']:.2f} deliveries / 1,000 joint steps.")
    if decision:
        lines+=['','## Predeclared episode-1,000 decision','',json.dumps(decision,indent=2),'']
    (folder/'PROGRESS.md').write_text('\n'.join(lines),encoding='utf-8')


def final_test_job(spec):
    label,seed,episode=spec
    checkpoint=OUT/'training'/f'seed_{seed}'/f'checkpoint_{episode:04d}.pt'
    command_job(['-m','recovery.evaluate','--checkpoint',str(checkpoint),'--seed-start',str(TEST_SEEDS[0]),
        '--episodes',str(len(TEST_SEEDS)),'--output',str(OUT/'final_test'/label/f'seed_{seed}')],
        OUT/'logs'/f'test_{label}_{seed}.log')
    return label,seed


def main():
    if OUT.exists():raise FileExistsError('Never overwrite a registered study')
    OUT.mkdir(parents=True);(OUT/'logs').mkdir();(OUT/'source').mkdir()
    filenames=['long_training.py','long_study.py','learn.py','dispatch.py','planner.py','evaluate.py']
    hashes={}
    for name in filenames:
        data=(ROOT/'recovery'/name).read_bytes();(OUT/'source'/name).write_bytes(data)
        hashes[name]=hashlib.sha256(data).hexdigest()
    plan=dict(created_at=utc_now(),algorithm_selection='Ordinary PPO chosen using prior recovery results; those tests are now development evidence for this new study',
        layout='warehouse_small',agents=2,requests=4,steps_per_episode=1000,training_seeds=SEEDS,
        fresh_initialization=True,maximum_episodes_per_policy=5000,maximum_training_joint_steps=15000000,
        validation_checkpoints=[0,1000,2000,3000,4000,5000],validation_seed_list=VALIDATION_SEEDS,
        episode_1000_gate=dict(minimum_relative_gain_over_untrained=.05,minimum_improving_seeds=2,
            require_at_least_random_control=True,maximum_zero_delivery_rate=.05,
            action='Continue to 5000 if all criteria pass; otherwise stop at 1000 and report the pilot'),
        subsequent_checkpoints='Report every 1000 episodes; no claim or requirement of monotonic improvement',
        final_test_seed_list=TEST_SEEDS,final_test_rule='After successful continuation: compare validation-selected aggregate checkpoint, fixed final checkpoint, initial models, and matched heuristics on new 50-episode test list. If selected equals final, evaluate once.',
        checkpoint_selection='One common episode chosen by highest mean validation throughput across all 3 seeds; ties choose earlier episode',
        resume='Save and restore model, optimizer, Python/NumPy/PyTorch RNG and minibatch-generator state at full update boundaries',
        source_sha256=hashes)
    write_json(OUT/'PLAN.json',plan)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    history=[];controls={};decision=None
    try:
        write_json(OUT/'status.json',dict(status='running',phase='validation_controls',updated_at=utc_now()))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(heuristic_job,['random','nearest','cost']))
        controls={mode:json.loads((OUT/'validation_controls'/mode/'summary.json').read_text()) for mode in ['random','nearest','cost']}
        for target in [1000,2000,3000,4000,5000]:
            write_json(OUT/'status.json',dict(status='running',phase='training',target_episode=target,updated_at=utc_now()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda seed:training_job(seed,target),SEEDS))
            if not history:history.append(stage_summary(0))
            current=stage_summary(target);history.append(current)
            append_csv(OUT/'learning_curve.csv',{k:current[k] for k in ['episode','steps_per_policy','mean','sd','zero_delivery_rate']})
            if target==1000:
                initial=history[0]
                improving=sum(a['throughput']>b['throughput'] for a,b in zip(current['per_policy'],initial['per_policy']))
                gain=current['mean']/initial['mean']-1
                passed=gain>=.05 and improving>=2 and current['mean']>=controls['random']['throughput'] and current['zero_delivery_rate']<=.05
                decision=dict(continue_to_5000=passed,relative_gain=gain,improving_seeds=improving,
                    validation_throughput=current['mean'],initial_throughput=initial['mean'],random_control=controls['random']['throughput'],
                    nearest_control=controls['nearest']['throughput'],zero_delivery_rate=current['zero_delivery_rate'],rule=plan['episode_1000_gate'])
                write_json(OUT/'EPISODE_1000_DECISION.json',decision)
            publish(history,controls,decision)
            print(json.dumps(dict(completed_episode=target,mean=current['mean'],sd=current['sd'],decision=decision)),flush=True)
            if target==1000 and not decision['continue_to_5000']:
                write_json(OUT/'status.json',dict(status='stopped_after_pilot',episode=1000,reason=decision,updated_at=utc_now()));return
        selected=max(history[1:],key=lambda row:row['mean'])['episode']
        write_json(OUT/'selection.json',dict(selected_episode=selected,rule=plan['checkpoint_selection']))
        write_json(OUT/'status.json',dict(status='running',phase='final_test',selected_episode=selected,updated_at=utc_now()))
        specs=[('initial',seed,0) for seed in SEEDS]+[('selected_validation',seed,selected) for seed in SEEDS]
        if selected!=5000:specs += [('fixed_final',seed,5000) for seed in SEEDS]
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(final_test_job,specs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda mode:heuristic_job(mode,'test_controls'),['random','nearest','cost']))
        write_json(OUT/'status.json',dict(status='completed',episode=5000,selected_episode=selected,
            fixed_final_alias='selected_validation' if selected==5000 else 'fixed_final',updated_at=utc_now()))
    except BaseException as error:
        write_json(OUT/'status.json',dict(status='failed',error=repr(error),updated_at=utc_now()));raise
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':main()
