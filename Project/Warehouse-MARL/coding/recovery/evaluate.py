"""Evaluate a saved selector or a matched heuristic in a fresh output folder."""
import argparse
import hashlib
from pathlib import Path

import torch

from warehouse_marl.utils import seed_everything, write_json
from .learn import Selector, evaluation
from .planner import environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--checkpoint',type=Path)
    group.add_argument('--heuristic',choices=['random','nearest','cost'])
    parser.add_argument('--layout',choices=['warehouse_small','warehouse_medium','warehouse_large'],default='warehouse_small')
    parser.add_argument('--agents',type=int,choices=[2,4],default=2)
    parser.add_argument('--seed-start',type=int,default=2100000000)
    parser.add_argument('--episodes',type=int,default=30)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.episodes<1:parser.error('--episodes must be positive')
    if args.output.exists():raise FileExistsError('Choose a new output folder; never overwrite evaluations')
    seed_everything(0,1);model=None
    if args.checkpoint:
        model=Selector();model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=False)['model']);model.eval()
    seeds=list(range(args.seed_start,args.seed_start+args.episodes))
    summary,_=evaluation(model,environment(args.layout,args.agents),seeds,mode='greedy' if model else args.heuristic,output=args.output)
    summary.update(layout=args.layout,agents=args.agents,evaluation_seed_list=seeds,
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() if args.checkpoint else None,
        purpose='User-invoked evaluation; separate from the immutable registered recovery batch')
    write_json(args.output/'summary.json',summary)
    print(summary)


if __name__=='__main__':main()
