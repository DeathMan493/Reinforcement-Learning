"""Independently reconcile held-out episode counts and publish readable tables."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from warehouse_marl.utils import write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/recovery_20261123'
DEST = ROOT.parent / 'documentation/recovery_results'
LABELS = {
    'random': 'Random tasks + A*', 'nearest': 'Nearest tasks + A*',
    'cost': 'Roundtrip heuristic + A*', 'untrained': 'Untrained neural + A*',
    'ppo_sparse': 'PPO + A*', 'ppo_cost': 'Cost-aware PPO + A*',
    'imitation_only': 'Imitation only + A*', 'imitation_ppo': 'Imitation + PPO + A*',
}


def main():
    results = json.loads((OUT / 'RECOVERY_RESULTS.json').read_text())
    assert results['status'] == 'complete', 'Wait for every registered evaluation.'
    assert len(results['per_policy']) == 108
    for registration in ['PLAN.json', 'GUIDED_PLAN.json']:
        plan = json.loads((OUT / registration).read_text())
        for name, expected in plan['source_sha256'].items():
            assert hashlib.sha256((OUT/'source'/name).read_bytes()).hexdigest() == expected, name
            assert hashlib.sha256((ROOT/'recovery'/name).read_bytes()).hexdigest() == expected, name
    for condition,seeds in [('ppo_sparse',[210,211,212]),('ppo_cost',[210,211,212]),('imitation_ppo',[220,221,222])]:
        for seed in seeds:
            with (OUT/'training'/condition/f'seed_{seed}'/'training.csv').open(newline='') as f:
                training=list(csv.DictReader(f))
            assert [int(r['episode']) for r in training] == list(range(1,501))
            assert int(training[-1]['steps']) == (520000 if condition=='imitation_ppo' else 500000)
    actual = []
    errors = []
    hashes = {}
    for published in results['per_policy']:
        condition, seed = published['condition'], published['seed']
        folder = OUT / 'evaluation' / published['layout'] / f"agents{published['agents']}" / condition / f'seed_{seed or 0}'
        with (folder / 'episodes.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        assert [int(r['seed']) for r in records] == list(range(2003000000, 2003000030))
        assert all(int(r['steps']) == 1000 for r in records)
        totals = {k: sum(int(r[k]) for r in records) for k in ['steps', 'deliveries', 'pickups', 'unloads', 'forward_attempts', 'blocked_forward_moves']}
        assert totals['pickups'] >= totals['deliveries']
        assert totals['blocked_forward_moves'] <= totals['forward_attempts']
        zero = sum(int(r['deliveries']) == 0 for r in records) / 30
        q = 1000 * totals['deliveries'] / totals['steps']
        for key, value in [('deliveries', totals['deliveries']), ('total_steps', totals['steps']), ('throughput', q), ('zero_delivery_rate', zero), ('blocked_forward_rate', totals['blocked_forward_moves'] / max(1, totals['forward_attempts']))]:
            if not math.isclose(published[key], value, abs_tol=1e-10):
                errors.append([str(folder), key, published[key], value])
        if published['checkpoint_sha256']:
            parent = 'ppo_sparse' if condition == 'untrained' else ('imitation_ppo' if condition == 'imitation_only' else condition)
            name = 'initial.pt' if condition == 'untrained' else ('imitation_only.pt' if condition == 'imitation_only' else 'final.pt')
            checkpoint = OUT / 'training' / parent / f'seed_{seed}' / name
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == published['checkpoint_sha256']
        hashes[str(folder.relative_to(ROOT) / 'episodes.csv')] = hashlib.sha256((folder / 'episodes.csv').read_bytes()).hexdigest()
        actual.append(dict(layout=published['layout'], agents=published['agents'], condition=condition, seed=seed,
                           episodes=30, q=q, zero=zero, **totals))
    assert not errors, errors
    DEST.mkdir(parents=True, exist_ok=True)
    table = []
    scenarios = list(dict.fromkeys((r['layout'], r['agents']) for r in actual))
    for layout, agents in scenarios:
        for condition in LABELS:
            selected = [r for r in actual if (r['layout'], r['agents'], r['condition']) == (layout, agents, condition)]
            scores = [r['q'] for r in selected]
            table.append(dict(warehouse=layout.removeprefix('warehouse_'), robots=agents, method=LABELS[condition],
                policies=len(selected), episodes=30*len(selected), deliveries=sum(r['deliveries'] for r in selected),
                throughput=statistics.mean(scores), training_seed_sd=statistics.stdev(scores) if len(scores)>1 else '',
                per_robot=statistics.mean(scores)/agents, zero_delivery_percent=100*statistics.mean(r['zero'] for r in selected),
                blocked_forward_percent=100*sum(r['blocked_forward_moves'] for r in selected)/max(1,sum(r['forward_attempts'] for r in selected)),
                pickups=sum(r['pickups'] for r in selected), unloads=sum(r['unloads'] for r in selected)))
    with (DEST/'all_results.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=table[0]);writer.writeheader();writer.writerows(table)
    lines=['# Planner-assisted recovery: audited results', '',
        'These are real simulator deliveries with an explicit A* navigation controller. The neural policy selects shelf tasks using global features. This is a separate hybrid method, not recovered decentralized primitive-action MAPPO.', '',
        'Primary training task: small warehouse, two robots. Other map/team configurations are secondary tests without retraining. Every policy uses the same 30 reserved test episodes per configuration. Learned rows average three independent policies; heuristic rows have one 30-episode evaluation and no training-seed SD.', '',
        'PPO and cost-aware PPO: 500,000 training joint steps/policy. Imitation only: 20,000 data-collection steps and 100 supervised epochs. Imitation + PPO: 520,000 total environment steps/policy, including imitation data collection. All learned evaluations use fixed final checkpoints and greedy task selection.', '']
    for layout, agents in scenarios:
        lines += [f'## {layout.removeprefix("warehouse_").title()} warehouse, {agents} robots', '',
            '| Method | Deliveries | Episodes | Throughput ± SD | Per robot | Zero-delivery % | Blocked-forward % |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for row in table:
            if (row['warehouse'],row['robots']) != (layout.removeprefix('warehouse_'),agents):continue
            sd=f" ± {row['training_seed_sd']:.2f}" if row['training_seed_sd']!='' else ''
            lines.append(f"| {row['method']} | {row['deliveries']} | {row['episodes']} | {row['throughput']:.2f}{sd} | {row['per_robot']:.2f} | {row['zero_delivery_percent']:.1f} | {row['blocked_forward_percent']:.2f} |")
        lines += ['']
    differences=[]
    lines += ['## Learning ablations', '',
        'These compare paired policy seeds on identical episode seeds. A positive delta means higher mean throughput after learning. No statistical significance claim is made from three policies.', '',
        '| Warehouse | Robots | Comparison | Mean throughput delta ± seed SD |',
        '|---|---:|---|---:|']
    for layout, agents in scenarios:
        for treatment,control,seeds in [('ppo_sparse','untrained',[210,211,212]),('ppo_cost','untrained',[210,211,212]),('imitation_ppo','imitation_only',[220,221,222])]:
            delta=[]
            for seed in seeds:
                a=next(r for r in actual if (r['layout'],r['agents'],r['condition'],r['seed'])==(layout,agents,treatment,seed))
                b=next(r for r in actual if (r['layout'],r['agents'],r['condition'],r['seed'])==(layout,agents,control,seed))
                delta.append(a['q']-b['q'])
            comparison=f'{LABELS[treatment]} minus {LABELS[control]}'
            differences.append(dict(layout=layout,agents=agents,comparison=comparison,policy_seed_deltas=delta,mean=statistics.mean(delta),sd=statistics.stdev(delta)))
            lines.append(f'| {layout.removeprefix("warehouse_")} | {agents} | {comparison} | {statistics.mean(delta):+.2f} ± {statistics.stdev(delta):.2f} |')
    lines += ['']
    lines += ['## Interpretation limits', '',
        '- Throughput is verified deliveries per 1,000 joint steps; per-robot throughput divides by team size.',
        '- Zero-delivery percentage measures episodes without any delivery, not full-task completion.',
        '- Blocked-forward percentage uses forward attempts as the denominator; it is not a collision or deadlock rate.',
        '- Raw delivery totals use different evaluation exposures: compare throughput rather than totals between heuristic and learned rows.',
        '- Any gain from adding planning cannot be attributed to PPO. Compare PPO against untrained and heuristic selectors, and imitation + PPO against imitation only.',
        '- The original local primitive-action MARL failures remain part of the project evidence. The new controller has a different information/action contract and larger training budget.', '']
    (DEST/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    write_json(DEST/'AUDIT.json',dict(status='passed',evaluations=108,heldout_episodes=3240,
        heldout_joint_steps=sum(r['steps'] for r in actual),checks=['episode seed order','1000-step horizons','independent delivery/reliability/blocked recomputation','checkpoint hashes','pickup/forward-count bounds'],episode_files_sha256=hashes))
    write_json(DEST/'audited_tables.json',table)
    write_json(DEST/'learning_ablations.json',differences)
    print(json.dumps(dict(status='passed',destination=str(DEST),primary=table[:8])),flush=True)


if __name__=='__main__':main()
