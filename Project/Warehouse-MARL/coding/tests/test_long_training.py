"""Verify a stage boundary does not change the actual learning trajectory."""
import torch

from recovery.long_training import train_stage


def test_staged_resume_matches_uninterrupted_training(tmp_path):
    continuous=tmp_path/'continuous'; staged=tmp_path/'staged'
    kwargs=dict(seed=317,interval=8,validation_seeds=[1111000000])
    train_stage(target=16,output=continuous,**kwargs)
    train_stage(target=8,output=staged,**kwargs)
    train_stage(target=16,output=staged,resume=True,**kwargs)
    a=torch.load(continuous/'latest.pt',map_location='cpu',weights_only=False)
    b=torch.load(staged/'latest.pt',map_location='cpu',weights_only=False)
    assert a['episode']==b['episode']==16
    assert all(torch.equal(a['model'][k],b['model'][k]) for k in a['model'])
    assert torch.equal(a['rng']['torch'],b['rng']['torch'])
    assert a['rng']['generator']==b['rng']['generator']
    for parameter,state in a['optimizer']['state'].items():
        for name,value in state.items():
            assert torch.equal(value,b['optimizer']['state'][parameter][name])
