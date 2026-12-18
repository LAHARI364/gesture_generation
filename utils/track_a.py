"""Training adapter. Use inputs() alone at inference."""
from pathlib import Path
from collections import Counter
import json,hashlib,math
from typing import NamedTuple,Optional
from schemas.models import ReactionCard
from utils.motion_dataset import require,MotionDataset
from utils.feature_dataset import FeatureDataset

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class ReactionTarget(NamedTuple):
    card: Optional[ReactionCard]
    source: str
    confidence: float
    category_mask: bool
    intensity_mask: bool
    reason: Optional[str]

def target(r,x,i):
    require((x['row'],x['listener'],x['speaker'],x['t0'],x['split'])==
            (i,Path(r['listener_file']).stem,Path(r['speaker_file']).stem,r['t0'],r['group']),
            f'Row mismatch at {i}')
    c=x['confidence']
    require(math.isfinite(c) and 0<=c<=1,'Bad confidence')
    if x['card'] is None:
        require(x['source']=='masked' and c==0 and bool(x.get('reason')),'Missing mask reason')
        return ReactionTarget(None,'masked',0,False,False,x['reason'])
    card=ReactionCard.model_validate(x['card'])
    require(x['source'] in ('weak_va','3P-IS_rule','3P-V_rule','1P-IS_rule'),'Unknown source')
    if x['source']=='weak_va':
        require(card.category in ('happy','sad','neutral') and x['events']==[],'Invalid weak card')
    else:
        require(any(e['kind']+'_rule'==x['source'] and card.category in e['hits']
                    and e['seconds']>=.5 for e in x['events']),'Unsupported human mapping')
    basis=x['intensity_basis']
    require(basis in ('arousal_proxy','imputed_exclude_from_intensity_loss'),'Bad intensity basis')
    return ReactionTarget(card,x['source'],c,True,basis=='arousal_proxy',None)

class TrackA:
    def __init__(self,motion,labels,split=None):
        require(split in (None,'train','val'),'Bad split')
        root=Path(labels)
        self.motion=motion
        self.meta=v=json.loads((root/'VERSION.txt').read_text())
        require(v['version']['manifest']==motion.version['manifest'] and
                v['rows']==len(motion) and sha(root/'targets.jsonl')==v['sha256'],'M6 version mismatch')
        self.items=[]
        with (root/'targets.jsonl').open() as f:
            for i,(r,line) in enumerate(zip(motion.features.rows,f,strict=True)):
                y=target(r,json.loads(line),i)
                if split is None or split==r['group']:
                    self.items.append((i,y))
    @classmethod
    def open(cls,version,split=None):
        paths=json.loads(Path(version).read_text())['paths']
        ds=FeatureDataset(paths['source'],paths['transcripts'],paths['features'])
        return cls(MotionDataset(ds,paths['motion']),paths['labels'],split)
    def __len__(self):
        return len(self.items)
    def inputs(self,i):
        return self.motion.inputs(self.items[i][0])
    def __getitem__(self,i):
        n,y=self.items[i]
        inputs,targets=self.motion[n]
        return inputs,(targets,y)
