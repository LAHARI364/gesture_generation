"""Read-only inventory. Never export transcript or annotation text."""
import csv, json, hashlib, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ID = re.compile(r'V\d+_S\d+_I\d+_P\d+[A-Za-z]?')
FIELDS = ['movement:emotion_scores','movement:emotion_valence','movement:emotion_arousal']

def structure(x, depth=0):
    if depth>6: return '...'
    if isinstance(x,dict):
        return {k:structure(v,depth+1) for k,v in list(x.items())[:35]
                if re.fullmatch(r'[\w.:-]{1,55}',k)}
    if isinstance(x,list):
        return [structure(x[0],depth+1)] if x else []
    return type(x).__name__

def flags(path, wanted):
    hits=defaultdict(set)
    if not path.exists(): return {'found':False}
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        cols=reader.fieldnames or []
        targets=[k for k in cols if 'annot' in k.lower() or 'imitator' in k.lower()]
        for row in reader:
            match=ID.search(' '.join(str(v) for v in row.values()))
            if match and match[0] in wanted:
                hits['matched'].add(match[0])
                for k in targets:
                    if str(row[k]).strip().lower() in ('1','true','yes','1.0'):
                        hits[k].add(match[0])
    return dict(columns=cols,matched=len(hits['matched']),flag_counts={k:len(hits[k]) for k in targets})

def run(manifest,data):
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    paths={Path(r['listener_file']) for r in rows}
    ids={p.stem for p in paths}
    if not paths or len(ids)!=len(paths): raise ValueError('Empty or ambiguous listener file IDs')
    assets=data/'seamless_interaction/assets'
    result=dict(manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),rows=len(rows),
                splits=Counter(r['group'] for r in rows),listeners=len(paths),
                filelist=flags(assets/'filelist.csv',ids))
    counts=Counter()
    extras=Counter()
    stats=defaultdict(list)
    layouts=defaultdict(Counter)
    structures={}
    json_hits=defaultdict(set)
    def inspect(file,kind):
        if file.stem not in ids: return
        json_hits[kind].add(file.stem)
        if kind not in structures or kind=='sibling':
            try:
                obj=json.loads(file.read_text(encoding='utf-8-sig'))
                if kind=='sibling' and isinstance(obj,dict):
                    obj={k:v for k,v in obj.items() if 'transcript' not in k.lower()}
                    for key,val in obj.items():
                        if re.search(r'1p|3p|annot|internal.state|rationale',key,re.I):
                            json_hits['embedded '+key].add(file.stem)
                            structures.setdefault('embedded '+key,structure(val))
                structures.setdefault(kind,structure(obj))
            except (ValueError,OSError): counts['json_read_error']+=1
    for i,p in enumerate(sorted(paths),1):
        if i%500==0: print('Checked',i,flush=True)
        sibling=p.with_suffix('.json')
        if sibling.exists(): inspect(sibling,'sibling')
        with np.load(p,allow_pickle=False) as z:
            for k in z.files:
                if re.search('emotion|arousal|valence|1p|3p|annot|movement:.*valid',k,re.I):
                    extras[k]+=1
            have=0
            for k in FIELDS:
                if k not in z: continue
                a=z[k]
                layouts[k][str((a.shape[1:],str(a.dtype)))]+=1
                if a.ndim==0 or not a.size or not np.issubdtype(a.dtype,np.number):
                    counts[k+' unusable']+=1
                    continue
                have+=1
                if 'smplh:is_valid' in z and len(a)!=len(z['smplh:is_valid']):
                    counts[k+' length_mismatch']+=1
                vals=a[np.isfinite(a)]
                counts[k+' nonfinite_values']+=a.size-vals.size
                if not vals.size: counts[k+' all_missing']+=1
                else: stats[k].extend(vals[::max(1,vals.size//100)][:100].tolist())
                if k==FIELDS[0] and a.ndim==2:
                    sums=a.sum(axis=1)
                    stats['score_row_sum'].extend(sums[np.isfinite(sums)][:100].tolist())
            counts['usable_fields_'+str(have)]+=1
    for name in ['seamless_interaction','seamless_full','seamless_splits']:
        root=data/name
        if not root.exists(): continue
        for folder in root.rglob('*'):
            if not re.search(r'^(1p|3p)([-_].*)?$|^annotations?$',folder.name,re.I): continue
            if not folder.is_dir(): continue
            for file in folder.glob('*.json'): inspect(file,folder.name)
    result.update(counts=counts,fields=extras,layouts=layouts,
                  sample_p01_p50_p99={k:np.percentile(v,[1,50,99]).round(5).tolist()
                                       for k,v in stats.items() if v},
                  json_files={k:len(v) for k,v in json_hits.items()},structure=structures,
                  asset_names=sorted(p.name for p in assets.glob('*'))[:40])
    return result

if __name__=='__main__':
    manifest,data,report=map(Path,sys.argv[1:])
    result=run(manifest,data)
    text=json.dumps(result,indent=2,allow_nan=False)
    report.write_text(text+'\n')
    print(text)
