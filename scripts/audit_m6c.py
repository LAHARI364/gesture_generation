import os,json,sys
from collections import Counter
from pathlib import Path
from scripts.m3_features import save
from schemas.constants import BIG_FIVE_ORDER,REACTION_CATEGORIES
from utils.track_a import TrackA,FeatureDataset,MotionDataset,sha,require

from scripts.m6_split import audit_split,held_out

def main():
    project=Path(os.environ['PROJECT'])
    cache=project/'storage/cache'
    reports=project/'reports'
    job=os.environ['SLURM_JOB_ID']
    def read(name):
        return json.loads((reports/name).read_text())
    b=read('m6b_'+str(int(sys.argv[1]))+'.json')
    m=read('m5d_1275883.json')
    require(m['integration_passed'] and b['version']['manifest']==m['version']['manifest'],'M5/M6 mismatch')
    require(b['version']['policy']==sha('configs/track_a/reaction_policy.json')
            and b['version']['script']==sha('scripts/m6_labels.py'),'M6B implementation changed')
    require(tuple(BIG_FIVE_ORDER)==tuple('OCEAN'),'Persona order changed')
    paths=dict(source=os.environ['SOURCE_CACHE'],transcripts=str(cache/'transcripts/1275661/full-03ic36cw'),
               features=str(cache/'m3'/m['m3_signature'][:16]),motion=m['path'],labels=b['path'])
    f=FeatureDataset(paths['source'],paths['transcripts'],paths['features'])
    motion=MotionDataset(f,paths['motion'])
    ds=TrackA(motion,paths['labels'])
    require(ds.meta==b and motion.version==m['version'] and f.done['signature']==m['m3_signature'],'Snapshot changed')
    require(len(ds)==27295,'Missing rows')
    split_report=audit_split(f.rows,{'train':22795,'val':4500})
    print('Split audit',split_report,flush=True)
    held_sources=Counter()
    counts={k:{name:Counter() for name in ('sources','categories','masked','modes')} for k in ('train','val')}
    people={k:set() for k in counts}
    sizes=Counter()
    intensity=Counter()
    for i in range(len(ds)):
        (x,sp),((y,li),r)=ds[i]
        w=y.window
        s=w.split
        require(x.persona.id==w.listener_id and len(x.persona.big_five)==5,'Persona mismatch')
        require((w.speaker_id,w.listener_id,s)==tuple(f.rows[i][k] for k in
                ('speaker_pkey','listener_pkey','group')),f'Loader identity mismatch at {i}')
        if s=='val' and held_out(w.listener_id):
            held_sources[r.source]+=1
        people[s].add(w.listener_id)
        sizes[s]+=1
        hist=counts[s]
        hist['modes'][w.reply_mode.value]+=1
        hist['sources'][r.source]+=1
        if r.category_mask: hist['categories'][r.card.category]+=1
        else: hist['masked'][r.reason]+=1
        intensity[s]+=int(r.intensity_mask)
        if (i+1)%2500==0: print('Audited',i+1,flush=True)
    require(sizes==split_report['rows'],'Loader split counts changed')
    for s,h in counts.items():
        for key in ('sources','categories','masked'):
            require(dict(h[key])==b['report'][s][key],s+' distribution mismatch')
    result=dict(split_audit=split_report,held_out_listener_sources=held_sources,integration_passed=True,status='experimental; label review pending',fgd_validated=False,
                paths=paths,rows=len(ds),splits=sizes,counts=counts,intensity_proxy_rows=intensity,
                listeners={s:len(ids) for s,ids in people.items()},categories=REACTION_CATEGORIES,
                persona_order=BIG_FIVE_ORDER,manifest=motion.version['manifest'],m3=f.done['signature'],
                transcripts=f.done['transcripts'],motion=motion.version,labels=b['sha256'],
                m6b=b['version'],m6b_job=sys.argv[1],audit_job=job)
    dest=reports/('m6c_'+job+'.json')
    save(dest,result)
    print(json.dumps(dict(rows=len(ds),splits=sizes,counts=counts,intensity_proxy_rows=intensity,
                          integration_passed=True,report=str(dest)),indent=2))
if __name__=='__main__':
    main()
