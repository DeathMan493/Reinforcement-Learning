"""Outcome and boundary checks for the separate planner-assisted experiment."""
import numpy as np
import pytest
import torch

from recovery.dispatch import Dispatch
from recovery.learn import Selector, evaluation
from recovery.planner import environment, run_planner
from warehouse_marl.utils import seed_everything


def test_planner_completes_real_deliveries_and_is_repeatable():
    a=run_planner(environment(),1000000000)
    b=run_planner(environment(),1000000000)
    assert a==b
    assert a['deliveries']>=1 and a['pickups']>=a['deliveries']
    assert a['unloads']>0 and a['steps']==1000


def test_dispatch_reserves_distinct_requested_shelves():
    d=Dispatch(environment())
    try:
        obs,mask=d.reset(1003000000)
        assert obs.shape==(4,12) and mask.sum()==4
        chosen=d.options[0].id
        _,mask,_,done,info=d.step(0)
        assert not done and info['duration']==0
        assert chosen not in [s.id for s in d.options]
        with pytest.raises(ValueError):d.step(4)
    finally:d.close()


def test_observed_episode_reward_reconciles_with_delivery_events():
    d=Dispatch(environment(),assignment_penalty=0)
    total=0
    try:
        _,mask=d.reset(1003000000)
        while not d.env.finished:
            _,mask,r,_,_=d.step(int(np.flatnonzero(mask)[0]));total+=r
        assert total==d.env.episode_deliveries and total>0
    finally:d.close()


def test_invalid_candidate_has_zero_probability_and_gradients_are_finite():
    seed_everything(200,1);m=Selector()
    x=torch.randn(3,4,12);mask=torch.tensor([[1,1,0,0],[1,0,0,0],[0,1,1,1]],dtype=torch.bool)
    dist,value=m(x,mask)
    assert torch.all(dist.probs[~mask]==0)
    loss=-dist.log_prob(dist.sample()).mean()+value.square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_guided_update_learns_valid_teacher_without_reward_advantage():
    """Isolate the added imitation gradient from PPO's reward gradient."""
    from recovery.guided import update
    seed_everything(201,1);m=Selector()
    x=torch.randn(12,4,12);x[:,:,4]=torch.tensor([.1,.4,.6,.8])
    mask=torch.tensor([[1,1,1,0]]*12,dtype=torch.bool)
    with torch.no_grad():
        dist,value=m(x,mask);actions=dist.sample();logs=dist.log_prob(actions)
        before=-dist.log_prob(torch.zeros(12,dtype=torch.long)).mean().item()
    rows=[dict(x=x[i].numpy(),mask=mask[i].numpy(),action=int(actions[i]),log=float(logs[i]),
               adv=0.,**{'return':float(value[i])}) for i in range(12)]
    optimizer=torch.optim.Adam(m.parameters(),lr=.0003)
    loss=update(m,optimizer,rows,np.random.default_rng(201),bc_weight=1.)
    with torch.no_grad():
        dist,_=m(x,mask)
        after=-dist.log_prob(torch.zeros(12,dtype=torch.long)).mean().item()
    assert np.isfinite(loss) and after<before
    assert torch.all(dist.probs[~mask]==0)
