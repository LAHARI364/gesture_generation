"""Experimental 25 Hz ConvoFusion adapter. See docs/milestone5b.md."""
import argparse, csv, hashlib, json, os, tempfile
from pathlib import Path
import numpy as np
from scripts.m5_fk import load, forward

def mapping(x):
    # Left/right digit bases in thumb, index, middle, ring, pinky order
    fingers = []
    for start, tip in [(22,52),(37,57)]:
        for i, offset in enumerate([12,0,3,9,6]):
            fingers.extend([start+offset+j for j in range(3)] + [tip+i])
    y = x[:,[15,12,13,3,6,16,18,20,20,17,19,21,21,
             1,4,7,10,10,2,5,8,11,11]+fingers].copy()
    # Explicit proxies, not measured end sites
    y[:,0] += x[:,15]-x[:,12]
    for wrist, base in [(7,23),(11,43)]:
        y[:,wrist+1] = y[:,[wrist,base,base+4,base+12,base+16]].mean(1)
    for toe in [16,21]:
        y[:,toe+1] += .4*(y[:,toe]-y[:,toe-1])
        y[:,toe+1,1] = y[:,toe,1]
    return y

def normalize(y, valid):
    # Already metres. Missing frames are excluded from floor and facing.
    if not valid.any():
        return np.zeros((len(y),189),np.float32)
    y = y.copy()
    y[:,:,1] -= y[valid,:,1].min()
    a = y[valid.argmax()]
    across = a[18]-a[13]+a[9]-a[5]
    f = np.cross([0.,1.,0.],across)
    if np.linalg.norm(f)<1e-8:
        raise ValueError('Degenerate initial orientation')
    s,_,c = f/np.linalg.norm(f)
    y -= a[0]*[1,0,1]
    y = y @ np.array([[c,0,s],[0,1,0],[-s,0,c]])
    y[:,1:] -= y[:,:1]
    y[:,23:43] -= y[:,7:8]
    y[:,43:] -= y[:,11:12]
    y[~valid] = 0
    return (3*y).reshape(len(y),189).astype('f4')

def window(x, ok, t, fps):
    q = np.round((t+np.arange(100)/25)*fps,9)
    lo, hi = np.floor(q).astype(int), np.ceil(q).astype(int)
    mask = (lo>=0)&(hi<len(x))
    lo,hi = lo.clip(0,len(x)-1),hi.clip(0,len(x)-1)
    mask &= ok[lo]&ok[hi]
    y = x[lo]+(q-lo)[:,None,None]*(x[hi]-x[lo])
    return normalize(y,mask),mask

def recording(path, model, mean, flip, anchored=True):
    with np.load(path,allow_pickle=False) as d:
        def get(k):
            return d['smplh:'+k]
        ok = get('is_valid').astype(bool)
        tr = get('translation').astype(float)
        p = np.concatenate([get('global_orient')[:,None],get('body_pose'),
                            get('left_hand_pose'),get('right_hand_pose')],1).astype(float)
    if p.shape != (len(ok),52,3) or tr.shape != (len(ok),3):
        raise ValueError(path)
    raw = tr.copy(),ok.copy()
    if anchored:
        tr.fill(0)
    ok &= np.isfinite(p).all((1,2)) & np.isfinite(tr).all(1)
    p[~ok], tr[~ok] = 0,0
    p[:,22:] += mean
    x = np.concatenate([mapping(forward(model,p[i:i+256],tr[i:i+256]))
                        for i in range(0,len(p),256)])
    if flip:
        x *= [1,-1,-1]
    return x,ok,raw

def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.replace(tmp,path)
        finally:
            tmp.unlink(missing_ok=True)

def audit(path, keys):
    with np.load(path,allow_pickle=False) as d:
        if set(d.files)!=set(keys)|{"source_translation","source_valid"}|{'valid_'+k for k in keys}:
            raise ValueError('Unexpected keys')
        count = 0
        for k in keys:
            x,m = d[k],d['valid_'+k]
            if (x.shape!=(100,189) or x.dtype!=np.float32 or m.shape!=(100,)
                or m.dtype!=bool or not np.isfinite(x).all() or np.any(x[~m])):
                raise ValueError('Bad cache '+str(path))
            count += int(m.sum())
    return count

def recover(arr):
    j = arr.reshape(-1,63,3).astype(float)/3
    j[:,23:43] += j[:,7:8]
    j[:,43:] += j[:,11:12]
    j[:,1:] += j[:,:1]
    return j

def preview(j):
    paths = [[0,1,2,5,6,7,8],[1,9,10,11,12],[1,4,3,13,14,15,16,17],
             [3,18,19,20,21,22],[13,18]]
    for w,b in [(7,23),(11,43)]:
        paths.extend([[w,*range(k,k+4)] for k in range(b,b+20,4)])
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800"><rect width="100%" height="100%" fill="white"/>']
    for i,frame in enumerate(j[np.linspace(0,len(j)-1,3).astype(int)]):
        for row,axis in enumerate([0,2]):
            xy=frame[:,[axis,1]]*[180,-180]+[200+i*400,380+400*row]
            for k,chain in enumerate(paths):
                pts=' '.join('%.2f,%.2f'%tuple(p) for p in xy[chain])
                color='#1167ab' if k==0 or 5<=k<10 else '#cf5232' if k==1 or k>=10 else '#283648'
                svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>')
    return ''.join(svg+['</svg>']).encode()

def quality(root,jobs,pilot):
    speeds=[]
    upright=frames=empty=0
    for path,keys in jobs.items():
        with np.load(root/(path.stem+'.npz'),allow_pickle=False) as z:
            raw=z['source_translation']
            if raw.ndim!=2 or raw.shape[1]!=3 or z['source_valid'].shape!=(len(raw),):
                raise ValueError('Bad translation metadata')
            for k in keys:
                m=z['valid_'+k]
                if not m.any():
                    empty+=1
                    continue
                j=recover(z[k])
                if not frames:
                    atomic(root/'preview.svg',lambda f:f.write(preview(j[m])))
                frames+=int(m.sum())
                upright+=int((j[m,0,1]>j[m][:,[13,18],1].mean(1)).sum())
                speeds.append(np.linalg.norm(np.diff(j,axis=0),axis=2).mean(1)[m[1:]&m[:-1]])
    d=np.concatenate(speeds)
    if not len(d):
        raise ValueError('No adjacent valid frames')
    stats=dict(upright_pct=round(100*upright/frames,4),empty_windows=empty,
               step_p50_p95_max=np.percentile(d,[50,95,100]).tolist())
    print(stats,flush=True)
    if empty or upright/frames<.99 or np.median(d)>.02 or np.percentile(d,95)>.08:
        raise ValueError('Review quality before continuing')
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--hands',choices=['flat','mean'],required=True)
    ap.add_argument('--axes',choices=['native','flip-yz'],required=True)
    ap.add_argument('--translation',choices=['anchored','original'],default='anchored')
    ap.add_argument('--full',action='store_true')
    a = ap.parse_args()
    jobs = {}
    with a.manifest.open() as f:
        for i,r in enumerate(csv.DictReader(f)):
            if not a.full and i>=100:
                break
            t = float(r['t0'])
            if abs(float(r['t1'])-t-4)>1e-5:
                raise ValueError('Window duration')
            for role in ['speaker','listener']:
                path = Path(r[role+'_file'])
                key = f'{t:.2f}'
                value = t,float(r['fps'])
                if jobs.setdefault(path,{}).setdefault(key,value)!=value:
                    raise ValueError('Conflicting time or FPS '+str(path))
    if not jobs or len({p.stem for p in jobs})!=len(jobs):
        raise ValueError('Empty manifest or duplicate recording stems')
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    info = dict(translation=a.translation,manifest=digest(a.manifest),model=digest(a.model),hands=a.hands,
                axes=a.axes,full=a.full,code=digest(Path(__file__)),
                fk=digest(Path(__file__).with_name('m5_fk.py')),fps=25,
                status='experimental proxies, not FGD validated')
    root = a.out/hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:16]
    root.mkdir(parents=True,exist_ok=True)
    print(root,flush=True)
    model = load(a.model)
    mean = 0
    if a.hands=='mean':
        with np.load(a.model,allow_pickle=False) as d:
            mean = np.stack([d['hands_meanl'],d['hands_meanr']]).reshape(30,3)
    total = valid = 0
    for i,(path,keys) in enumerate(jobs.items(),1):
        dest = root/(path.stem+'.npz')
        total += len(keys)
        if dest.exists():
            valid += audit(dest,keys)
            continue
        x,ok,raw = recording(path,model,mean,a.axes=='flip-yz',a.translation=='anchored')
        data = dict(source_translation=raw[0],source_valid=raw[1])
        for k,(t,fps) in keys.items():
            data[k],data['valid_'+k] = window(x,ok,t,fps)
        atomic(dest,lambda f: np.savez(f,**data))
        valid += audit(dest,keys)
        if i%25==0:
            print(i,'/',len(jobs),flush=True)
    if not valid:
        raise ValueError('No valid frames')
    info.update(quality=quality(root,jobs,not a.full) if a.translation=='anchored' else None,recordings=len(jobs),windows=total,valid_frames=valid,masked_frames=100*total-valid)
    report = json.dumps(info,indent=2)
    atomic(root/'VERSION.txt',lambda f:f.write(report.encode()))
    print(report)
    print('done')

if __name__=='__main__':
    main()
