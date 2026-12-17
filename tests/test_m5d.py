from pathlib import Path
from types import SimpleNamespace
import tempfile,json
import numpy as np
from utils.motion_dataset import MotionDataset,audit_motion

class Fixture:
    rows=[dict(speaker_file='a.npz',listener_file='b.npz',t0=0,group='train')]
    done=dict(manifest='m',signature='s')
    keys={'wavlm':{'a':{'0.00'},'b':{'0.00'}}}
    def __len__(self):
        return 1
    def __getitem__(self,i):
        return 'x', SimpleNamespace(window=SimpleNamespace(split='train'))
    def inputs(self,i):
        return 'x'

def test_integration():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        v=dict(manifest='m',full=True,fps=25,translation='anchored',axes='flip-yz',
               hands='flat',recordings=2,windows=2,valid_frames=200,masked_frames=0)
        (root/'VERSION.txt').write_text(json.dumps(v))
        for n,stem in enumerate('ab',1):
            np.savez(root/(stem+'.npz'),source_translation=np.zeros((120,3)),
                     source_valid=np.ones(120,bool),**{'0.00':np.full((100,189),n,'f4'),
                     'valid_0.00':np.ones(100,bool)})
        ds=MotionDataset(Fixture(),root)
        assert audit_motion(ds)['valid_frames']==200
        assert ds[0][1][1][0].mean()==2
        (root/'b.npz').unlink()
        assert ds.inputs(0)[1][0].mean()==1
        with np.testing.assert_raises(ValueError):
            audit_motion(ds)
        v['full']=False
        (root/'VERSION.txt').write_text(json.dumps(v))
        with np.testing.assert_raises(ValueError):
            MotionDataset(Fixture(),root)
