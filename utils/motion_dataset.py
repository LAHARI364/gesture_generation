"""M5C adapter. Keep listener motion out of conditioning."""
import json
from pathlib import Path
from collections import Counter
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


class MotionDataset:
    def __init__(self, features, directory):
        self.features = features
        self.root = Path(directory)
        self.version = v = json.loads((self.root/'VERSION.txt').read_text())
        require(v['manifest'] == features.done['manifest'], 'Manifest mismatch')
        require(v['full'] is True and v['fps']==25 and v['translation']=='anchored'
                and v['axes']=='flip-yz' and v['hands']=='flat', 'Unexpected motion configuration')
        keys = features.keys['wavlm']
        require(v['recordings']==len(keys) and v['windows']==sum(map(len,keys.values())),
                'M3/M5 coverage mismatch')

    def __len__(self):
        return len(self.features)

    def motion(self, i, role):
        require(role in ('speaker','listener'), 'Invalid role')
        r = self.features.rows[i]
        stem = Path(r[role+'_file']).stem
        key = f"{r['t0']:.2f}"
        with np.load(self.root/(stem+'.npz'),allow_pickle=False) as z:
            x,m = z[key],z['valid_'+key]
        require(x.shape==(100,189) and x.dtype==np.float32 and np.isfinite(x).all()
                and m.shape==(100,) and m.dtype==bool and m.any() and not x[~m].any(),
                f'Invalid motion {stem} {key}')
        return x,m

    def inputs(self,i):
        return self.features.inputs(i), self.motion(i,'speaker')

    def __getitem__(self,i):
        x,y = self.features[i]
        return (x,self.motion(i,'speaker')), (y,self.motion(i,'listener'))


def audit_motion(ds):
    keys = ds.features.keys['wavlm']
    require({p.stem for p in ds.root.glob('*.npz')}==set(keys),'Recording set mismatch')
    for stem,times in keys.items():
        with np.load(ds.root/(stem+'.npz'),allow_pickle=False) as z:
            names = times | {'valid_'+k for k in times} | {'source_translation','source_valid'}
            require(set(z.files)==names and len(z.files)==len(names),stem)
            t,m = z['source_translation'],z['source_valid']
            require(m.ndim==1 and m.dtype==bool and t.shape==(len(m),3) and len(m)>0,stem)
    seen = set()
    splits = Counter()
    valid = 0
    for i,r in enumerate(ds.features.rows):
        (_,sp),(target,li) = ds[i]
        require(target.window.split==r['group'],'Split mismatch')
        splits[r['group']] += 1
        for role,(_,mask) in [('speaker',sp),('listener',li)]:
            stem = Path(r[role+'_file']).stem
            k = f"{r['t0']:.2f}"
            require(k in keys[stem], 'Missing M3 window')
            if (stem,k) not in seen:
                valid += int(mask.sum())
                seen.add((stem,k))
        if (i+1)%2500==0:
            print('Checked',i+1,flush=True)
    v = ds.version
    require(len(seen)==v['windows'] and valid==v['valid_frames']
            and 100*len(seen)-valid==v['masked_frames'],'Frame totals mismatch')
    return dict(rows=len(ds),splits=splits,unique_windows=len(seen),recordings=len(keys),
                valid_frames=valid,masked_frames=v['masked_frames'],version=v,
                m3_signature=ds.features.done['signature'],path=str(ds.root))
