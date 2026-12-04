"""Explicit global-state routing baseline, never presented as learned navigation."""
import heapq
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from rware.warehouse import Action

from warehouse_marl.config import EnvironmentConfig
from warehouse_marl.environment import WarehouseEnv
from warehouse_marl.warehouse_maps import WAREHOUSE_LAYOUTS

VECTORS=((0,-1),(1,0),(0,1),(-1,0))
DIR_INDEX={0:0,3:1,1:2,2:3}


def environment(layout='warehouse_small', agents=2, radius=2):
    return EnvironmentConfig(env_id=f'rware-tiny-{agents}ag-v2',n_agents=agents,
        episode_limit=1000,sensor_range=radius,standard_requests=4,easy_requests=8,
        layout=WAREHOUSE_LAYOUTS[layout])


def route(raw, agent, target, occupied=frozenset()):
    """Orientation-aware A* with physical shelves blocking loaded robots."""
    start=(agent.x,agent.y,DIR_INDEX[agent.dir.value])
    if start[:2]==target:return []
    h,w=raw.grid_size
    loaded=agent.carrying_shelf is not None
    heap=[(abs(start[0]-target[0])+abs(start[1]-target[1]),0,start)]
    costs={start:0};parents={}
    while heap:
        _,g,state=heapq.heappop(heap)
        if g!=costs[state]:continue
        x,y,d=state
        if (x,y)==target:
            path=[]
            while state!=start:
                state,action=parents[state];path.append(action)
            return path[::-1]
        successors=[((x,y,(d-1)%4),Action.LEFT.value),((x,y,(d+1)%4),Action.RIGHT.value)]
        dx,dy=VECTORS[d];nx,ny=x+dx,y+dy
        if 0<=nx<w and 0<=ny<h and (nx,ny) not in occupied:
            shelf=int(raw.grid[1,ny,nx])
            if not loaded or shelf==0 or shelf==agent.carrying_shelf.id:
                successors.append(((nx,ny,d),Action.FORWARD.value))
        for nxt,act in successors:
            ng=g+1
            if ng<costs.get(nxt,10**9):
                costs[nxt]=ng;parents[nxt]=(state,act)
                heapq.heappush(heap,(ng+abs(nxt[0]-target[0])+abs(nxt[1]-target[1]),ng,nxt))
    return None


@dataclass
class Job:
    shelf_id:int
    home:tuple
    phase:str='pickup'
    goal:tuple|None=None
    path:list=field(default_factory=list)


class Coordinator:
    """Task reservation and explicit pickup/deliver/return options."""
    def __init__(self,config):
        self.env=WarehouseEnv(config)
        self.jobs=[None]*config.n_agents
        self.stuck=np.zeros(config.n_agents,dtype=int)
        self.pickups=self.unloads=0
        self.blocked=self.forwards=0

    def reset(self,seed):
        self.env.reset(seed);self.jobs=[None]*self.env.n_agents
        self.stuck[:]=0;self.pickups=self.unloads=self.blocked=self.forwards=0

    def candidates(self,i):
        """Requested, uncarried, unreserved shelves; exact identities stay internal."""
        raw=self.env.raw
        reserved={j.shelf_id for j in self.jobs if j is not None}
        loaded={a.carrying_shelf.id for a in raw.agents if a.carrying_shelf is not None}
        return [s for s in raw.request_queue if s.id not in reserved|loaded]

    def assign(self,i,shelf):
        assert self.jobs[i] is None
        assert shelf.id in {s.id for s in self.candidates(i)}
        self.jobs[i]=Job(shelf.id,(shelf.x,shelf.y))

    def ready(self,i):return self.jobs[i] is None

    def one_step(self):
        raw=self.env.raw
        actions=np.zeros(raw.n_agents,dtype=np.int64)
        positions={(a.x,a.y) for a in raw.agents}
        reserved=set()
        for i in np.roll(np.arange(raw.n_agents),self.env.elapsed_steps//10):
            i=int(i);agent=raw.agents[i];job=self.jobs[i]
            if job is None:continue
            if job.phase=='pickup':
                shelf=raw.shelfs[job.shelf_id-1]
                target=(shelf.x,shelf.y)
                if agent.carrying_shelf is not None:
                    job.phase='deliver';job.path=[]
                elif (agent.x,agent.y)==target:
                    actions[i]=Action.TOGGLE_LOAD.value;continue
            if job.phase=='deliver':
                if job.goal is None:
                    choices=[(route(raw,agent,tuple(g)),tuple(g)) for g in raw.goals]
                    choices=[(p,g) for p,g in choices if p is not None]
                    if not choices:continue
                    _,job.goal=min(choices,key=lambda v:len(v[0]))
                target=job.goal
            elif job.phase=='return':
                target=job.home
                if (agent.x,agent.y)==target:
                    actions[i]=Action.TOGGLE_LOAD.value;continue
            occupied=(positions-{(agent.x,agent.y)})|reserved
            # A cached action sequence remains valid unless the next move is obstructed.
            if job.path and job.path[0]==Action.FORWARD.value:
                dx,dy=VECTORS[DIR_INDEX[agent.dir.value]];nx,ny=agent.x+dx,agent.y+dy
                if (nx,ny) in occupied:job.path=[]
            if not job.path:
                job.path=route(raw,agent,target,occupied) or []
            if job.path:
                actions[i]=job.path.pop(0)
                if actions[i]==Action.FORWARD.value:
                    dx,dy=VECTORS[DIR_INDEX[agent.dir.value]];reserved.add((agent.x+dx,agent.y+dy))
        before=[a.carrying_shelf for a in raw.agents]
        old=[(a.x,a.y) for a in raw.agents]
        transition=self.env.step(actions)
        delivered=set(raw.request_queue.delivered_ids)
        completed=np.zeros(raw.n_agents,dtype=np.float32)
        for i,a in enumerate(raw.agents):
            self.pickups+=int(before[i] is None and a.carrying_shelf is not None)
            self.unloads+=int(before[i] is not None and a.carrying_shelf is None)
            job=self.jobs[i]
            if job is None:continue
            if job.phase=='pickup' and a.carrying_shelf is not None:
                job.phase='deliver';job.path=[]
            if job.shelf_id in delivered:
                job.phase='return';job.goal=None;job.path=[]
                completed[i]=1
            if job.phase=='return' and a.carrying_shelf is None:
                self.jobs[i]=None
            if actions[i]==Action.FORWARD.value and old[i]==(a.x,a.y):job.path=[]
        self.blocked+=transition.blocked_forward_moves;self.forwards+=transition.forward_attempts
        return transition,completed,actions

    def close(self):self.env.close()


def run_planner(config,seed,mode='nearest',record=False):
    c=Coordinator(config);c.reset(seed);rng=np.random.default_rng(seed)
    trace=[]
    try:
        while not c.env.finished:
            for i in range(c.env.n_agents):
                if not c.ready(i):continue
                options=c.candidates(i)
                if not options:continue
                a=c.env.raw.agents[i]
                if mode=='random':s=options[int(rng.integers(len(options)))]
                else:s=min(options,key=lambda s:abs(s.x-a.x)+abs(s.y-a.y))
                c.assign(i,s)
            t,_,actions=c.one_step()
            if record:
                trace.append(dict(step=c.env.elapsed_steps,deliveries=t.deliveries,actions=actions.tolist(),positions=[(a.x,a.y) for a in c.env.raw.agents]))
        return dict(seed=seed,steps=c.env.elapsed_steps,deliveries=c.env.episode_deliveries,
            throughput=1000*c.env.episode_deliveries/c.env.elapsed_steps,
            pickups=c.pickups,unloads=c.unloads,forward_attempts=c.forwards,
            blocked_forward_moves=c.blocked,trace=trace)
    finally:c.close()
