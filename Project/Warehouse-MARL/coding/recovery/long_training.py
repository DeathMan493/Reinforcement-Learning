"""Resumable, staged extension of the unchanged planner-assisted PPO learner."""
import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from warehouse_marl.utils import append_csv, seed_everything, write_json
from .dispatch import Dispatch
from .learn import Selector, evaluation, update
from .planner import environment

VALIDATION_SEEDS = list(range(1010000000, 1010000030))


def capture_rng(rng):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), generator=rng.bit_generator.state)


def restore_rng(state, rng):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch']); rng.bit_generator.state = state['generator']


def train_stage(seed, target, output, resume=False, interval=1000, validation_seeds=None):
    """Targets/intervals must align with eight-episode PPO update batches."""
    if target < 1 or target % 8 or interval < 1 or interval % 8 or target % interval:
        raise ValueError('Target and interval must align with complete eight-episode batches')
    seeds = list(VALIDATION_SEEDS if validation_seeds is None else validation_seeds)
    out = Path(output)
    if out.exists() and not resume:
        raise FileExistsError('Use a fresh output folder or explicit --resume')
    if resume and not (out/'latest.pt').exists():
        raise FileNotFoundError('Resume checkpoint missing')
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(seed, 1)
    model = Selector()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)
    rng = np.random.default_rng(seed+9000)
    dispatcher = Dispatch(environment(), assignment_penalty=0.)
    settings = dict(seed=seed, condition='ppo_sparse', algorithm='unchanged shared PPO + explicit A*',
        layout='warehouse_small', agents=2, steps_per_episode=1000, requests=4,
        task='continuous replenishment; finite 1000-step horizon', interval=interval,
        validation_seeds=seeds, training_seed_base=seed*1000000,
        ppo_epochs=8, ppo_batch_episodes=8, clip=.2, entropy=.01, lr=.0003,
        discount_per_joint_step=.999, gae_lambda_per_decision=.95,
        objective='actual delivery rewards, no assignment penalty, no imitation',
        information='global task features; explicit global planner controls primitive actions',
        initialization='fresh; not resumed from older model-only 500-episode checkpoints')
    start_episode = 0; elapsed_before = 0.
    if resume:
        saved = torch.load(out/'latest.pt', map_location='cpu', weights_only=False)
        if saved['config'] != settings:raise ValueError('Resume configuration differs')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start_episode = saved['episode']; elapsed_before = saved['wall_seconds']
        if target <= start_episode:raise ValueError('Target must exceed completed checkpoint')
        with (out/'training.csv').open(newline='') as f: logged=list(csv.DictReader(f))
        if len(logged) != start_episode or int(logged[-1]['episode']) != start_episode:
            raise ValueError('Uncommitted log tail; preserve and reconcile before resuming')
        restore_rng(saved['rng'], rng)
    else:
        write_json(out/'config.json', settings)
    started = time.perf_counter()

    def validate_and_save(episode):
        state = capture_rng(rng)
        try:
            model.eval()
            summary, _ = evaluation(model, environment(), seeds,
                output=out/'validation'/f'episode_{episode:04d}')
        finally:
            model.train(); restore_rng(state, rng)
        append_csv(out/'validation.csv', dict(episode=episode, steps=episode*1000,
            throughput=summary['throughput'], zero_delivery_rate=summary['zero_delivery_rate']))
        filename = out/f'checkpoint_{episode:04d}.pt'
        if filename.exists():raise FileExistsError(filename)
        payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng(rng),
            episode=episode, config=settings, wall_seconds=elapsed_before+time.perf_counter()-started)
        temporary = filename.with_suffix('.pt.tmp'); torch.save(payload, temporary); temporary.replace(filename)
        shutil.copy2(filename, out/'latest.pt.tmp'); (out/'latest.pt.tmp').replace(out/'latest.pt')
        summary['checkpoint_sha256'] = hashlib.sha256(filename.read_bytes()).hexdigest()
        write_json(out/'validation'/f'episode_{episode:04d}'/'summary.json', summary)
        print(json.dumps(dict(seed=seed, episode=episode, validation=summary['throughput'],
                              zero=summary['zero_delivery_rate'])), flush=True)

    try:
        if not resume:validate_and_save(0)
        batch=[]
        for ep in range(start_episode, target):
            obs, mask = dispatcher.reset(seed*1000000+ep); trajectory=[]
            while not dispatcher.env.finished:
                with torch.no_grad():
                    dist, value = model(torch.from_numpy(obs), torch.from_numpy(mask))
                    action = dist.sample(); log = dist.log_prob(action)
                next_obs, next_mask, reward, _, info = dispatcher.step(int(action))
                trajectory.append(dict(x=obs.copy(), mask=mask.copy(), action=int(action), log=float(log),
                    value=float(value), reward=reward, discount=.999**info['duration']))
                obs, mask = next_obs, next_mask
            carry=0.; next_value=0.
            for row in reversed(trajectory):
                delta=row['reward']+row['discount']*next_value-row['value']
                carry=delta+row['discount']*.95*carry
                row['adv']=carry; row['return']=carry+row['value']; next_value=row['value']
            batch.extend(trajectory)
            loss=update(model, optimizer, batch, rng) if (ep+1)%8==0 else None
            if loss is not None:batch=[]
            append_csv(out/'training.csv',dict(episode=ep+1, steps=(ep+1)*1000,
                deliveries=dispatcher.env.episode_deliveries, assignments=dispatcher.assignments,
                training_reward=sum(r['reward'] for r in trajectory), loss=loss,
                wall_seconds=elapsed_before+time.perf_counter()-started))
            if (ep+1)%100==0:
                write_json(out/'status.json',dict(status='training', episode=ep+1, target=target))
                print(json.dumps(dict(seed=seed, episode=ep+1, training_deliveries=dispatcher.env.episode_deliveries)),flush=True)
            if (ep+1)%interval==0:
                assert not batch
                validate_and_save(ep+1)
        write_json(out/'status.json',dict(status='stage_complete',episode=target,steps=target*1000,
            checkpoint_sha256=hashlib.sha256((out/'latest.pt').read_bytes()).hexdigest()))
    finally:dispatcher.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--target',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    train_stage(args.seed,args.target,args.output,args.resume)
