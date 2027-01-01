import unittest,wave,tempfile
from types import SimpleNamespace as NS
from pathlib import Path
from prepare import pack,timing,choose,models
import numpy as np
class Checks(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
    def test_timing_csv(self):
        p=self.root
        src=p/'a.npz'
        np.savez(src,source_valid=np.ones(100,bool))
        with wave.open(str(p/'a.wav'),'wb') as f:
            f.setparams((1,2,16000,0,'NONE','none'))
            f.writeframes(bytes(128000))
        r=dict(speaker_file=str(src),listener_file=str(src),t0=0,t1=4,interaction='a')
        ds=NS(motion=NS(root=p,features=NS(rows=[r])))
        for rate,count in [(25,0),(24,2)]:
            (p/'manifest_subset.csv').write_text(f'interaction,t0,speaker_file,listener_file,fps\na,0,{src},{src},{rate}\n')
            self.assertEqual(timing(ds,p,[0],p)['above_40ms'],count)
    def test_split(self):
        rows=[dict(speaker={},listener={},group=g,listener_mode=m,listener_pkey=str(i))
            for g in ['val','train'] for m in ('SILENT','BACKCHANNEL','REPLY') for i in range(18)]
        for r in rows:
            for k in ('speaker','listener'):r[k]['incomplete_recording']=False
        indexes=choose(rows)
        self.assertEqual(len(set(indexes)),32)
        self.assertEqual(indexes,choose(rows))
        self.assertTrue(all(rows[i]['group']=='train' for i in indexes))
    def test_pack(self):
        a=np.zeros((199,768),np.float16)
        m=np.ones(100,bool)
        m[3]=False
        q=np.zeros((100,189),np.float32),m
        x=NS(persona=NS(id='P',big_five=[.4]*5),speaker=NS(transcript='',wavlm_features=a))
        y=NS(window=NS(listener_id='P',reply_mode=NS(value='SILENT')),listener_wavlm=a)
        rx=NS(intensity_mask=False,category_mask=False,card=None)
        b=pack([((x,q),((y,q),rx))],[0])
        self.assertEqual(b['category'][0],-1)
        self.assertEqual(int(b['velocity_valid'].sum()),97)
        self.assertEqual(b['speaker_audio'].dtype,np.float32)
        a[0,0]=np.nan
        with self.assertRaises(ValueError): pack([((x,q),((y,q),rx))],[0])
    def test_inventory(self):
        p=self.root
        r={'review':[]}
        models(NS(partner=p),p,r)
        self.assertTrue(r['review'])
        base=p/'baseline_convofusion'
        for name in ('beatdndspk_joints_rld_1','beatdnd_joints_vae_1'):
            d=base/'experiments/convofusion'/name/'checkpoints'
            d.mkdir(parents=True)
            (d/'one.ckpt').write_bytes(b'dummy')
            if 'spk' in name: (d.parent/'config_1_train.yaml').write_text('dummy')
        (base/'convofusion').mkdir()
        (base/'convofusion/a.py').write_text('self.scheduler')
        r={'review':[]}
        models(NS(partner=p),p,r)
        self.assertFalse(r['review'])
