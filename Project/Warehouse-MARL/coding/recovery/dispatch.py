"""Globally observed task-selection MDP over explicit planner-controlled options.

This changes both observation and action abstractions from the historical local
primitive-action agents. Performance must be reported as planner-assisted PPO,
never as a recovery of the original decentralized MAPPO policies.
"""
from collections import deque
import numpy as np

from .planner import Coordinator, VECTORS


class Dispatch:
    features=12
    candidates_count=4

    def __init__(self,config,assignment_penalty=0.0):
        self.control=Coordinator(config)
        self.penalty=assignment_penalty
        self.i=None;self.options=[];self.assignments=0

    @property
    def env(self):return self.control.env

    def reset(self,seed):
        self.control.reset(seed);self.assignments=0
        raw=self.env.raw;h,w=raw.grid_size
        d=np.full((h,w),10000.,dtype=np.float32)
        q=deque()
        for x,y in raw.goals:d[y,x]=0;q.append((x,y))
        while q:
            x,y=q.popleft()
            for dx,dy in VECTORS:
                nx,ny=x+dx,y+dy
                if 0<=nx<w and 0<=ny<h and raw.grid[1,ny,nx]==0 and d[ny,nx]>d[y,x]+1:
                    d[ny,nx]=d[y,x]+1;q.append((nx,ny))
        self.dist=d
        return self.observe()

    def observe(self):
        if self.env.finished:return np.zeros((4,12),np.float32),np.ones(4,dtype=bool)
        raw=self.env.raw;h,w=raw.grid_size
        self.i=None;self.options=[]
        # Deterministic index priority, identical under all task selectors.
        for i in range(raw.n_agents):
            if self.control.ready(i):
                options=self.control.candidates(i)
                if options:self.i=i;self.options=options;break
        if self.i is None:raise RuntimeError('No dispatch opportunity; advance before observing')
        a=raw.agents[self.i]
        result=np.zeros((4,12),np.float32);mask=np.zeros(4,dtype=bool)
        for k,s in enumerate(self.options):
            dx,dy=s.x-a.x,s.y-a.y
            approach=abs(dx)+abs(dy)
            nearby=[self.dist[s.y+vy,s.x+vx] for vx,vy in VECTORS if 0<=s.x+vx<w and 0<=s.y+vy<h]
            deliver=min(nearby)+1
            other=min((abs(s.x-b.x)+abs(s.y-b.y) for j,b in enumerate(raw.agents) if j!=self.i),default=h+w)
            result[k]=[dx/w,dy/h,abs(dx)/w,abs(dy)/h,approach/(h+w),deliver/(h+w),
                (approach+2*deliver)/(h+w),other/(h+w),a.x/w,a.y/h,raw.n_agents/4,1-self.env.elapsed_steps/1000]
            mask[k]=True
        assert np.isfinite(result).all() and mask.any()
        self.current_features=result
        return result,mask

    def step(self,action):
        if self.i is None or not 0<=action<len(self.options):raise ValueError('Invalid task index')
        oldsteps=self.env.elapsed_steps
        cost=float(self.current_features[action,6])
        self.control.assign(self.i,self.options[action]);self.assignments+=1
        reward=0.0;deliveries=0
        while not self.env.finished:
            # Other idle robots may be dispatched in the same joint step (duration 0).
            ready=any(self.control.ready(i) and self.control.candidates(i) for i in range(self.env.n_agents))
            if ready:break
            t,_,_=self.control.one_step();reward+=t.reward;deliveries+=t.deliveries
        duration=self.env.elapsed_steps-oldsteps
        reward-=self.penalty*cost
        obs,mask=self.observe()
        return obs,mask,reward,self.env.finished,dict(duration=duration,deliveries=deliveries,assignment_cost=cost)

    def close(self):self.control.close()
