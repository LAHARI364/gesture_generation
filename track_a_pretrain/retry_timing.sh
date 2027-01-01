#!/bin/bash
#SBATCH --job-name=gesture_timing
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
work="$SLURM_SUBMIT_DIR"
root="${GESTURE_ROOT:?Set GESTURE_ROOT}"
cd "$root"
source "$root/setup_track_a.sh"
cd "$work"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
python -u - "${TRACK_A_VERSION:-$root/storage/cache/VERSION.txt}" "$SLURM_JOB_ID" <<'PY'
import sys, csv, json, struct, hashlib, os
from pathlib import Path
import numpy as np

def check(ok,msg):
    if not ok: raise ValueError(msg)

def duration(path):
    with path.open('rb') as f:
        end=os.fstat(f.fileno()).st_size
        magic,size,typ=struct.unpack('<4sI4s',f.read(12))
        check(magic==b'RIFF' and typ==b'WAVE' and size+8<=end, f'Invalid RIFF WAV {path}')
        end=size+8
        fmt=None
        data=None
        while f.tell()+8<=end:
            name,n=struct.unpack('<4sI',f.read(8))
            pos=f.tell()
            check(pos+n<=end,f'Truncated chunk {path}')
            if name==b'fmt ':
                check(n>=16 and fmt is None,f'Invalid format chunk {path}')
                tag,ch,sr,rate,align,bits=struct.unpack('<HHIIHH',f.read(16))
                if tag==65534 and n>=40:
                    f.seek(pos+24)
                    tag=struct.unpack('<I',f.read(4))[0]
                check(tag in (1,3) and ch>0 and sr>0 and align>0 and rate==sr*align
                      and ch*((bits+7)//8)==align and (tag!=3 or bits in (32,64)), f'Unsupported format {tag} {path}')
                fmt=(sr,align,tag)
            elif name==b'data':
                check(data is None,f'Multiple audio chunks {path}')
                data=n
            f.seek(pos+n+(n%2))
        check(fmt and data and data%fmt[1]==0,f'Invalid WAV length {path}')
        return data/(fmt[0]*fmt[1]),fmt[2]

def run(v,job):
    prev=json.loads(Path(f'runs/{int(os.environ["DATA_JOB"])}/summary.json').read_text())
    check(prev['rows_read']==27295 and prev['full'] and prev['errors']==["data ModuleNotFoundError No module named 'soundfile'"],'Unexpected prior job')
    check(hashlib.sha256(v.read_bytes()).hexdigest()==prev['version_sha256'],'Master version changed')
    paths=json.loads(v.read_text())['paths']
    manifest=Path(paths['source'])/'manifest_subset.csv'
    motion=Path(paths['motion'])
    check(hashlib.sha256(manifest.read_bytes()).hexdigest()==prev['manifest'],'Manifest changed')
    check(json.loads((motion/'VERSION.txt').read_text())['manifest']==prev['manifest'],'Motion version mismatch')
    rates={}
    formats={}
    drift=[]
    flagged=[]
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for i,r in enumerate(csv.DictReader(f)):
            fps,t=map(float,(r['fps'],r['t1']))
            check(np.isfinite([fps,t]).all() and fps>0 and t>0, f'Bad time at {i}')
            for role in ('speaker','listener'):
                src=Path(r[role+'_file'])
                if src not in rates:
                    with np.load(motion/(src.stem+'.npz'),allow_pickle=False) as z:
                        n=len(z['source_valid'])
                    seconds,tag=duration(src.with_suffix('.wav'))
                    check(n>0 and seconds>0,f'Empty source {src}')
                    rates[src]=n/seconds
                    formats[tag]=formats.get(tag,0)+1
                d=abs(fps/rates[src]-1)*t*1000
                drift.append(d)
                if d>40: flagged.append(dict(row=i,role=role,ms=d))
            if (i+1)%5000==0: print('Checked',i+1)
    check(len(drift)==2*prev['rows_read'],'Incomplete scan')
    out=Path('runs')/job
    out.mkdir(exist_ok=False)
    info=dict(previous_job=int(os.environ["DATA_JOB"]),manifest=prev['manifest'],recordings=len(rates),wav_formats=formats,
              role_windows=len(drift),drift_ms_median_p95_max=np.percentile(drift,[50,95,100]).tolist(),
              above_40ms=len(flagged),result='REVIEW' if flagged else 'TIMING_OK')
    (out/'timing_review.json').write_text(json.dumps(sorted(flagged,key=lambda x:-x['ms']),indent=2))
    (out/'timing.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))
run(Path(sys.argv[1]),sys.argv[2])
PY
