import numpy as np
from scripts.m6_labels import annotations,evidence,label,movement,tags

def test_negation():
    assert not tags('She is not amused')
    assert tags('He looks concerned')==['concern']

def test_time():
    obj={'annotations:3P-IS':[dict(start_ts=4,end_ts=6,annotation='amused')]}
    assert annotations(obj,0,4,10)==[]
    assert annotations(obj,4,8,1) is None
    r=label(annotations(obj,4,8,10),{})
    assert r['card']['category']=='amusement' and 'imputed' in r['intensity_basis']

def test_conflict():
    e=dict(kind='3P-IS',seconds=2,hits=['happy','angry'])
    assert label([e],{})['reason']=='conflicting_mentions'

def test_weak():
    s=np.zeros((120,8))
    s[:,4]=3
    for perm in (s,s[:,::-1]):
        f=evidence((perm,np.full(120,.5),np.full(120,.2),np.ones(120)),0,4,30)
        assert label([],f)['card']['category']=='happy'

def test_mask():
    assert label([],evidence(movement({}),0,4,30))['card'] is None
    assert label([],dict(coverage=.1))['card'] is None

def test_priority():
    e=dict(kind='3P-IS',seconds=4,hits=['empathy'])
    assert label([e],dict(arousal=.2))['card']['category']=='empathy'
    assert label([dict(e,hits=[])],{})['card'] is None
