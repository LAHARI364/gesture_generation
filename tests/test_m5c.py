import numpy as np
from scripts.m5c import mapping,normalize,window,audit,atomic

def test_order():
    x = np.broadcast_to(np.arange(62,dtype=float)[None,:,None],(1,62,3))
    y = mapping(x)
    assert y.shape==(1,63,3)
    assert list(y[0,23:43,0])==[34,35,36,52,22,23,24,53,25,26,27,54,31,32,33,55,28,29,30,56]
    assert list(y[0,43::4,0])==[49,37,40,46,43]
    assert y[0,8,0]==(20+34+22+31+28)/5

def test_norm():
    x = np.random.default_rng(3).normal(size=(100,63,3))
    ok = np.ones(100,bool)
    y = normalize(x,ok)
    rot = np.array([[0,0,1],[0,1,0],[-1,0,0]])
    np.testing.assert_allclose(y,normalize(x@rot+[1,2,3],ok),atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(y[:,69:72],axis=1),
                               3*np.linalg.norm(x[:,23]-x[:,7],axis=1),rtol=1e-6)

def test_mask():
    x = np.zeros((240,63,3))
    x[:,18,0] = -1
    x[:,0,2] = np.arange(240)
    ok = np.ones(240,bool)
    ok[121] = False
    y,m = window(x,ok,4,30.002)
    assert not m[:2].any() and m[2:].all()
    assert not y[:2].any()
    np.testing.assert_allclose(y[-1,2],97*30.002/25*3,rtol=1e-6)

def test_cache():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as d:
        p = Path(d)/'test.npz'
        atomic(p,lambda f:np.savez(f,source_valid=np.ones(1),source_translation=np.zeros((1,3)),x=np.zeros((100,189),'f4'),valid_x=np.ones(100,bool)))
        assert audit(p,['x'])==100

def test_resume():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from unittest.mock import patch
    from scripts.m5c import main
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        v=np.zeros((6890,3))
        v[15,1]=1
        v[2,0]=v[17,0]=-1
        np.savez(p/'model.npz',v_template=v,J_regressor=np.eye(52,6890),
                 kintree_table=np.stack([np.arange(52)-1,np.arange(52)]),
                 weights=np.zeros((6890,52),'f4'),posedirs=np.zeros((6890,3,459),'f4'))
        a=p/'a.npz'
        np.savez(a,**{'smplh:'+k:np.zeros((120,)+s) for k,s in
                 [('translation',(3,)),('global_orient',(3,)),('body_pose',(21,3)),
                 ('left_hand_pose',(15,3)),('right_hand_pose',(15,3))]},
                 **{'smplh:is_valid':np.ones(120,bool)})
        (p/'m.csv').write_text(f'speaker_file,listener_file,t0,t1,fps\n{a},{a},0,4,30\n')
        with patch('sys.argv',['pilot','--manifest',str(p/'m.csv'),'--model',str(p/'model.npz'),
                               '--hands','flat','--axes','native','--out',str(p/'out')]):
            main()
            with patch('scripts.m5c.recording',side_effect=AssertionError):
                main()

def test_anchor():
    from scripts.m5c import recording
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'source.npz'
        tr=np.arange(9).reshape(3,3)
        np.savez(path,**{'smplh:'+k:np.zeros((3,)+s) for k,s in
                 [('global_orient',(3,)),('body_pose',(21,3)),('left_hand_pose',(15,3)),('right_hand_pose',(15,3))]},
                 **{'smplh:is_valid':np.ones(3,bool),'smplh:translation':tr})
        with patch('scripts.m5c.forward',lambda model,p,t:np.repeat(t[:,None,:],62,axis=1)):
            x,_,raw=recording(path,None,0,True)
            np.testing.assert_array_equal(raw[0],tr)
            assert not x.any()
            y,_,_=recording(path,None,0,True,False)
            np.testing.assert_array_equal(y[:,7],tr*[1,-1,-1])
