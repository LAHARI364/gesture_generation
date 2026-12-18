"""Experimental listener targets. Never pass to the conditioning branch."""
import csv, hashlib, json, os, re, sys, tempfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from schemas.models import ReactionCard
from schemas.constants import REACTION_CATEGORIES

WORDS={
'neutral':'neutral|unemotional|indifferent',
'happy':'happy|happiness|joyful|delighted|pleased',
'sad':'sad|sadness|saddened|unhappy|sorrowful',
'surprised':'surprised|surprise|startled|astonished',
'angry':'angry|anger|furious|enraged',
'fearful':'fearful|afraid|scared|terrified|frightened',
'disgusted':'disgusted|disgust|repulsed',
'concern':'concerned|worried|concern|worry',
'amusement':'amused|amusement|laughing|laughs|laughed|giggling|chuckling',
'empathy':'empathetic|empathic|empathizing|empathy|sympathetic'}
def tags(text):
    if re.search(r"\b(no|not|never|without|barely|less|isn.t|wasn.t|doesn.t|unsure)\b|n.t\b",text,re.I):
        return []
    return sorted(k for k,v in WORDS.items() if re.search(r'\b('+v+r')\b',text,re.I))

def annotations(obj,t,end,duration):
    out=[]
    for key in ['1P-IS','3P-IS','3P-V','1P-R','3P-R']:
        for i,e in enumerate(obj.get('annotations:'+key,[]) or []):
            a,b=float(e['start_ts']),float(e['end_ts'])
            if not 0<=a<b<=duration+1:
                return None
            overlap=min(end,b)-max(t,a)
            if overlap<=0: continue
            hits=tags(str(e['annotation']))
            if key=='3P-V': hits=[h for h in hits if h=='amusement']
            out.append(dict(kind=key,index=i,seconds=round(overlap,5),hits=hits))
    return out

def movement(z):
    names=['movement:'+k for k in ['emotion_scores','emotion_valence','emotion_arousal','is_valid']]
    if any(k not in z for k in names): return None
    s,v,a,m=[z[k] for k in names]
    n=len(s)
    if s.shape!=(n,8) or any(x.shape not in [(n,),(n,1)] for x in [v,a,m]):
        raise ValueError('Unexpected movement layout')
    if n!=len(z['smplh:is_valid']): raise ValueError('Unaligned movement stream')
    return s,v.ravel(),a.ravel(),m.ravel()

def evidence(arr,t,end,fps):
    if arr is None: return {}
    lo,hi=[int(np.ceil(u*fps-1e-8)) for u in (t,end)]
    s,v,a,m=[x[lo:hi] for x in arr]
    ok=(m==1)&np.isfinite(s).all(1)&(np.abs(v)<=1)&(np.abs(a)<=1)
    fraction=float(ok.sum()/max(1,hi-lo))
    if fraction<.6: return dict(coverage=fraction)
    s=s[ok].astype(float)
    freq=np.bincount(s.argmax(1),minlength=8)/len(s)
    return dict(coverage=fraction,valence=float(np.median(v[ok])),arousal=float(np.median(a[ok])),
                score_means=s.mean(0).tolist(),dominant_index=int(freq.argmax()),
                stability=float(freq.max()),margin=float(np.median(np.diff(np.sort(s,axis=1)[:,-2:],axis=1))))

def label(events,f):
    result=dict(card=None,source='masked',confidence=0.,events=events,movement=f)
    def skip(reason):
        return dict(result,reason=reason)
    def assign(cat,source,conf,intensity,basis):
        card=ReactionCard(category=cat,intensity=float(np.clip(intensity,0,1)),secondary=None)
        return dict(result,card=card.model_dump(),source=source,confidence=round(conf,5),intensity_basis=basis)
    if events is None: return skip('timestamp_review')
    candidates=[e for e in events if e['kind'] in ('1P-IS','3P-IS','3P-V') and e['seconds']>=.5 and e['hits']]
    labels={h for e in candidates for h in e['hits']}
    if len(labels)>1: return skip('conflicting_mentions')
    if labels:
        first=candidates[0]['kind']
        overlap=max(e['seconds'] for e in candidates if e['kind']==first)
        # Only use listener arousal as a proxy. Otherwise impute and flag.
        measured='arousal' in f
        return assign(labels.pop(),first+'_rule',min(1,overlap/4),
                      (1+f['arousal'])/2 if measured else .5,
                      'arousal_proxy' if measured else 'imputed_exclude_from_intensity_loss')
    if events: return skip('unresolved_annotation')
    if not f: return skip('no_movement')
    if 'stability' not in f: return skip('low_coverage')
    if f['stability']<.6 or f['margin']<=0: return skip('ambiguous_scores')
    v,a=f['valence'],f['arousal']
    if v>=.35 and a>=.1: cat='happy'
    elif v<=-.3 and a<=0: cat='sad'
    elif abs(v)<=.08 and abs(a)<=.12: cat='neutral'
    else: return skip('ambiguous_affect')
    return assign(cat,'weak_va',f['stability']*f['coverage'],(a+1)/2,'arousal_proxy')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,text):
    with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False) as f:
        f.write(text)
    os.replace(f.name,p)

def run(project,source):
    manifest=source/'manifest_subset.csv'
    policy=project/'milestone6/configs/track_a/reaction_policy.json'
    audit=json.loads((project/'reports/m6a_1276310.json').read_text())
    if digest(manifest)!=audit['manifest']: raise ValueError('Changed manifest')
    if set(json.loads(policy.read_text())['categories'])!=set(REACTION_CATEGORIES): raise ValueError('Schema mismatch')
    version=dict(manifest=digest(manifest),policy=digest(policy),script=digest(Path(__file__)),
                 units='seconds_assumed',status='experimental weak targets',score_order='unverified')
    root=project/'storage/cache/m6b'/hashlib.sha256(json.dumps(version,sort_keys=True).encode()).hexdigest()[:16]
    parts=root/'parts'
    parts.mkdir(parents=True,exist_ok=True)
    print(root,flush=True)
    with manifest.open() as f: rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for i,r in enumerate(rows): groups[Path(r['listener_file'])].append(i)
    if len(rows)!=27295 or len(groups)!=2459: raise ValueError('Unexpected snapshot')
    results=[None]*len(rows)
    for n,(p,indices) in enumerate(groups.items(),1):
        js=p.with_suffix('.json')
        signature=[(q.stat().st_size,q.stat().st_mtime_ns) for q in (p,js)]
        part=parts/(hashlib.sha256(str(p).encode()).hexdigest()+'.json')
        cached=json.loads(part.read_text()) if part.exists() else {}
        if cached.get('signature')!=[list(x) for x in signature]:
            obj=json.loads(js.read_text())
            with np.load(p,allow_pickle=False) as z:
                arr=movement(z)
                length=len(z['smplh:is_valid'])
                records=[]
                for i in indices:
                    r=rows[i]
                    t,end,fps=map(float,(r['t0'],r['t1'],r['fps']))
                    ev=annotations(obj,t,end,length/fps)
                    out=label(ev,evidence(arr,t,end,fps))
                    records.append(dict(row=i,listener=p.stem,speaker=Path(r['speaker_file']).stem,
                                        t0=t,split=r['group'],**out))
            cached=dict(signature=signature,records=records)
            write(part,json.dumps(cached,allow_nan=False))
        if [x['row'] for x in cached['records']]!=indices: raise ValueError('Cache mismatch')
        for x in cached['records']:
            if x['card'] is not None: ReactionCard.model_validate(x['card'])
            results[x['row']]=x
        if n%250==0: print('Processed',n,flush=True)
    report={}
    for split in ['train','val']:
        subset=[x for x in results if x['split']==split]
        report[split]=dict(rows=len(subset),sources=Counter(x['source'] for x in subset),
            categories=Counter(x['card']['category'] for x in subset if x['card']),
            masked=Counter(x['reason'] for x in subset if not x['card']),
            annotation_overlap=sum(bool(x['events']) for x in subset),
            dominant_indices=Counter(str(x['movement']['dominant_index']) for x in subset if 'dominant_index' in x['movement']))
    dest=root/'targets.jsonl'
    write(dest,''.join(json.dumps(x,allow_nan=False)+'\n' for x in results))
    summary=dict(version=version,path=str(root),rows=len(results),sha256=digest(dest),report=report)
    text=json.dumps(summary,indent=2)
    write(root/'VERSION.txt',text)
    write(project/'reports'/('m6b_'+os.environ['SLURM_JOB_ID']+'.json'),text)
    print(text)
if __name__=='__main__':
    run(Path(os.environ['PROJECT']),Path(os.environ['SOURCE_CACHE']))
