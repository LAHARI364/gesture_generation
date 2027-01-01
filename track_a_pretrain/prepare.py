"""Part A for gesture_generation 5b7b40b. Reads private data, writes only run reports."""
import argparse, csv, json, random, os, sys, traceback, platform
from pathlib import Path
from collections import Counter
from importlib.metadata import version, PackageNotFoundError
import numpy as np
from scripts.m3_features import sha, require
from scripts.m6_split import audit_split, held_out
from schemas.constants import REACTION_CATEGORIES
from utils.track_a import TrackA

def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

def pack(ds,indices):
    """Return NumPy arrays. Ground-truth listener inputs are only for teacher-forced training."""
    rows=[]
    for i in indices:
        (x,(sp,sm)),((y,(li,lm)),r)=ds[i]
        require(x.persona.id==y.window.listener_id,'Wrong listener')
        require(not r.intensity_mask or r.category_mask,'Orphan intensity')
        rows.append(dict(speaker_motion=sp,listener_motion=li,speaker_valid=sm,listener_valid=lm,
            speaker_audio=np.asarray(x.speaker.wavlm_features,np.float32),
            real_listener_audio=np.asarray(y.listener_wavlm,np.float32),
            ocean=np.asarray(x.persona.big_five,np.float32),
            category=REACTION_CATEGORIES.index(r.card.category) if r.category_mask else -1,
            intensity=np.float32(r.card.intensity if r.intensity_mask else 0),
            category_mask=r.category_mask,intensity_mask=r.intensity_mask,
            speaker_text_present=bool(x.speaker.transcript.strip()),
            transcript_silent=y.window.reply_mode.value=='SILENT'))
    b={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    for k,shape in [('speaker_motion',(100,189)),('listener_motion',(100,189)),
                    ('speaker_valid',(100,)),('listener_valid',(100,)),('ocean',(5,)),
                    ('speaker_audio',(199,768)),('real_listener_audio',(199,768))]:
        require(b[k].shape==(len(indices),*shape) and np.isfinite(b[k]).all(),k)
    b['velocity_valid']=b['listener_valid'][:,1:] & b['listener_valid'][:,:-1]
    return b

def timing(ds,source,indices,out):
    import wave
    rates={}
    errors=[]
    selected=set(indices)
    with (source/'manifest_subset.csv').open(encoding='utf-8-sig',newline='') as f:
        for i,(r,m) in enumerate(zip(ds.motion.features.rows,csv.DictReader(f),strict=True)):
            if i not in selected: continue
            require(r['interaction']==m['interaction'] and float(m['t0'])==r['t0'],'Manifest mismatch')
            for role in ('speaker','listener'):
                src=Path(r[role+'_file'])
                require(str(src)==m[role+'_file'],'Role mismatch')
                if src not in rates:
                    with np.load(ds.motion.root/(src.stem+'.npz'),allow_pickle=False) as z:
                        n=len(z['source_valid'])
                    wav=str(src.with_suffix('.wav'))
                    try:
                        with wave.open(wav,'rb') as f_wav:
                            duration=f_wav.getnframes()/f_wav.getframerate()
                    except wave.Error:
                        import soundfile as sf
                        duration=sf.info(wav).duration
                    require(n>0 and duration>0,'Empty source')
                    rates[src]=n/duration
                drift=abs(float(m['fps'])/rates[src]-1)*float(r['t1'])*1000
                errors.append((drift,i,role))
    errors.sort(reverse=True)
    write(out/'timing_review.json',[dict(row=i,role=k,ms=d) for d,i,k in errors if d>40])
    return dict(recordings=len(rates),role_windows=len(errors),
        drift_ms_median_p95_max=np.percentile([e[0] for e in errors],[50,95,100]).tolist(),
        above_40ms=sum(d>40 for d,_,_ in errors))

def choose(rows):
    rng=random.Random(42)
    pilot=[]
    for mode,n in [('SILENT',10),('BACKCHANNEL',11),('REPLY',11)]:
        ids=[i for i,r in enumerate(rows) if r['group']=='train' and r['listener_mode']==mode
             and not any(r[role]['incomplete_recording'] for role in ('speaker','listener'))]
        rng.shuffle(ids)
        unique={}
        for i in ids: unique.setdefault(rows[i]['listener_pkey'],i)
        require(len(unique)>=n,'Too few distinct train listeners for '+mode)
        pilot.extend(list(unique.values())[:n])
    rng.shuffle(pilot)
    return pilot

def data(a,out,report):
    ver=json.loads(a.version.read_text())
    report['version_sha256']=sha(a.version)
    require(ver.get('integration_passed',True) is True,'Failed integration snapshot')
    ds=TrackA.open(a.version)
    rows=ds.motion.features.rows
    report['split']=split=audit_split(rows,dict(train=22795,val=4500))
    require((split['held_out_listener_rows'],split['held_out_listeners'])==(2695,18),'Release mismatch')
    require(ds.motion.version['manifest']==ds.motion.features.done['manifest'],'Manifest mismatch')
    report['manifest']=ds.motion.version['manifest']
    report['m3']=ds.motion.features.done['signature']
    report['labels']=ds.meta['sha256']
    for k in ('manifest','m3','labels'):
        if k in ver: require(ver[k]==report[k],'Master mismatch '+k)
    modes=Counter()
    labels=Counter()
    groups={}
    for i,(idx,y) in enumerate(ds.items):
        r=rows[i]
        require(idx==i and groups.setdefault(r['interaction'],r['group'])==r['group'],'Cross-split interaction')
        g='unseen' if held_out(r['listener_pkey']) else r['group']
        modes[g+'/'+r['listener_mode']]+=1
        labels[g+'/'+y.source+'/category='+str(y.category_mask)+'/intensity='+str(y.intensity_mask)]+=1
    report.update(modes_disjoint=modes,label_groups=labels)
    pilot=choose(rows)
    write(out/'pilot.json',dict(manifest=report['manifest'],index_space='TrackA.open(version) without split',rows=pilot))
    b=pack(ds,pilot)
    report['batch']={k:[list(v.shape),str(v.dtype)] for k,v in b.items()}
    report['pilot_listeners']=len({rows[i]['listener_pkey'] for i in pilot})
    report['pilot_valid_frames']=int(b['listener_valid'].sum())
    print('Pilot batch OK',report['pilot_valid_frames'],flush=True)
    report['status']='Pilot loaded. Full checks pending.'
    write(out/'summary.json',report)
    if a.full:
        valid=masked=0
        for j in range(0,len(ds),8):
            b=pack(ds,range(j,min(j+8,len(ds))))
            valid+=int(b['listener_valid'].sum())
            masked+=int((~b['listener_valid']).sum())
            if j%1000==0: print('Read',j,'of',len(ds),flush=True)
        report.update(listener_frames_valid=valid,listener_frames_masked=masked)
    report['rows_read']=len(ds) if a.full else len(pilot)
    report['timing']=timing(ds,Path(ver['paths']['source']),range(len(ds)) if a.full else pilot,out)
    if report['timing']['above_40ms']: report['review'].append('Inspect timing_review.json against actual timestamps')

def models(a,out,report):
    root=a.partner/'baseline_convofusion'
    exp=root/'experiments/convofusion'
    candidates={}
    for name,pattern in dict(config='beatdndspk_joints_rld_*/config_*_train.yaml',
                 vae='beatdnd_joints_vae_*/checkpoints/*.ckpt',
                 diffusion='beatdndspk_joints_rld_*/checkpoints/*.ckpt').items():
        files=sorted(exp.glob(pattern))
        candidates[name]=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in files]
        if len(files)!=1 or any(not x['bytes'] for x in candidates[name]):
            report['review'].append('Check '+name+' candidates')
    report['native_counts']={k:len(v) for k,v in candidates.items()}
    files=sorted((a.partner/'storage/checkpoints').glob('*.pt'))
    candidates['custom']=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    report['custom_count']=len(files)
    write(out/'inventory.json',candidates)
    hits=[]
    for p in sorted((root/'convofusion').rglob('*.py')):
        for i,line in enumerate(p.read_text(errors='replace').splitlines(),1):
            if any(k in line for k in ('def test_diffusion_forward','def _diffusion','self.denoiser','self.scheduler','self.vae','self.noise_scheduler')):
                hits.append(f'{p.relative_to(root)}:{i} {line.strip()}')
    (out/'native_calls.txt').write_text('\n'.join(hits)+'\n')
    if not hits: report['review'].append('Native source not located')

def main():
    p=argparse.ArgumentParser()
    for key in ('version','partner','out'): p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    report=dict(snapshot='5b7b40b',python=platform.python_version(),full=a.full,review=[],errors=[])
    for pkg in ('torch','transformers','numpy','pydantic','soundfile','omegaconf','diffusers'):
        try: report[pkg]=version(pkg)
        except PackageNotFoundError: report[pkg]='absent'
    for fn in (models,data):
        try: fn(a,out,report)
        except Exception as e:
            traceback.print_exc()
            report['errors'].append(fn.__name__+' '+type(e).__name__+' '+str(e))
        write(out/'summary.json',report)
    report.pop('status',None)
    report['result']='ERROR' if report['errors'] else 'REVIEW' if report['review'] else 'FULL_READ_OK' if a.full else 'PILOT_READ_OK'
    write(out/'summary.json',report)
    print(json.dumps(report,indent=2))
    return int(bool(report['errors']))
if __name__=='__main__': sys.exit(main())
